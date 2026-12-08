"""Start or resume the registered GSPO experiment. The pinned gspo16 module runs its workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

from after_bp_planned_times import lock, read, save, sha


# The only changes between these registered ship_margin_es versions were in final() and summarize().
VERDICT_CHANGE = ("5d5e9dfec63cfd3a08509eae165f7649dc7d82cd95e68ceebb87238ccb8376cc",
                  "20deef89fd0dfe16ef71cb792013947e558a30734081eb736af10c41a30cef29")


def same_first_update(base, plan, cfg):
    keys = ("start_sha256", "frozen", "score", "seed", "group_size", "centers_per_generation",
            "lr", "epochs", "clip", "reference_kl")
    seeds = cfg["training"][0]
    if (any(base[k] != cfg[k] for k in keys) or base["training"][0] != seeds
            or plan["training"] != seeds or plan["generation"] != 1 or not plan["shared_samples"]
            or plan["group_size"] != cfg["group_size"] or plan["model_sha256"] != cfg["start_sha256"]
            or "gspo" not in plan["arms"] or "gspo" not in base["methods"] or "gspo" not in cfg["methods"]
            or any(base["manifests"][str(s)] != cfg["manifests"][str(s)] for s in seeds)):
        return False
    old, new = dict(base["code"]), dict(cfg["code"])
    old.pop("group_dispatch_reserved.py", None)  # source campaign's evaluation entry
    new.pop("gspo16.py", None)                   # destination campaign's driver
    if (old["ship_margin_es.py"], new["ship_margin_es.py"]) == VERDICT_CHANGE:
        old["ship_margin_es.py"] = new["ship_margin_es.py"]
    return old == new


def check_model(engine, path, registration, parent, cfg):
    net, _, data = engine.ct.est.restore(path, device="cpu")
    if (data.get("arm") != "gspo" or data.get("registration") != registration
            or data.get("parent_sha256") != parent or len(data["group_stats"]) != cfg["epochs"]
            or not data.get("group_optimizer", {}).get("state")):
        raise ValueError(f"Incompatible GSPO training state: {path}")
    opt = engine.gt.torch.optim.Adam(engine.ct.est.policy_params(net), lr=cfg["lr"])
    opt.load_state_dict(data["group_optimizer"])
    if any(group["lr"] != cfg["lr"] for group in opt.param_groups):
        raise ValueError(f"GSPO learning rate changed: {path}")
    return data["group_stats"]


def pilot(engine, cfg):
    c = engine.campaign
    reports = c.REPO / "outputs/reports/yr332_group_dispatch"
    week = reports / "week-pilot"
    path = c.CACHE / "group-dispatch/week-pilot/gspo.pt"
    if not (path.is_file() and (week / "fit-gspo.json").is_file()):
        return None
    base, plan, fit = (read(p) for p in (reports / "registration.json", week / "registration.json",
                                         week / "fit-gspo.json"))
    if not same_first_update(base, plan, cfg):
        return None
    plan_id = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    source_reg = sha(reports / "registration.json")
    if (plan["original_registration"] != source_reg or fit["registration"] != plan_id
            or plan["sources"]["group_dispatch_week.py"] != sha(engine.SCRIPTS / "group_dispatch_week.py")
            or fit["sha256"] != sha(path) or fit["runs"] != len(plan["training"]) * cfg["group_size"]):
        raise ValueError("Weekly pilot checkpoint or its training evidence changed")
    if check_model(engine, path, source_reg, cfg["start_sha256"], cfg) != fit["epochs"]:
        raise ValueError("Pilot optimizer update does not match its report")
    return path, fit, source_reg


def controls(engine, cfg, generation, workers):
    seeds = cfg["training"][generation]
    validation = cfg["validation"] if generation in cfg["validation_generations"] else []

    def run(seed):
        subprocess.run([sys.executable, "-X", "utf8", str(engine.SELF), "job",
                        str(generation), str(seed), "-1"], check=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run, [*validation, *seeds]))
    if generation == 0:
        for seed in validation:
            row = read(engine.campaign.ROOT / "gspo/g00" / str(seed) / "-1/receipt.json")
            base = read(engine.ct.OUT / "runs" / f"{seed}-final-00.json")
            if row["complete"] != base["complete"] or any(abs(v) > 1e-7 for v in engine.gt.deltas(row, base).values()):
                raise ValueError(f"Greedy start mismatch on {seed}")


def resume(engine, cfg, workers, *, inspect=False):
    c = engine.campaign
    directory, reports = c.ROOT / "gspo", c.OUT / "gspo"
    registry, parent = sha(c.REG), cfg["start_sha256"]
    generations = cfg["generations"]
    last = 0
    for g in range(generations):
        receipt = reports / f"g{g:02}.json"
        model = directory / f"theta-{g+1:02}.pt"
        if not receipt.exists():
            break
        row = read(receipt)
        if (row["generation"] != g or row["registration"] != registry or row["parent_sha256"] != parent
                or not model.is_file() or sha(model) != row["model_sha256"]):
            raise ValueError(f"Invalid saved generation: {receipt}")
        parent, last = row["model_sha256"], g + 1
    if any((reports / f"g{g:02}.json").exists() or (directory / f"theta-{g+1:02}.pt").exists()
           for g in range(last + 1, generations)):
        raise ValueError(f"Missing generation {last + 1} before a later checkpoint")
    if last:
        previous = read(reports / f"g{last-1:02}.json")
        check_model(engine, directory / f"theta-{last:02}.pt",
                    previous.get("source_registration", registry), previous["parent_sha256"], cfg)
    if last == generations:
        return last
    model = directory / f"theta-{last+1:02}.pt"
    # A published model without a receipt can also be a crash between two atomic writes.
    source = None
    if last == 0:
        native = model.exists() and engine.gt.torch.load(
            model, map_location="cpu", weights_only=True).get("registration") == registry
        if not native:
            source = pilot(engine, cfg)
    if source:
        path, fit, source_reg = source
        digest = fit["sha256"]
        if model.exists() and sha(model) != digest:
            raise ValueError(f"Conflicting saved model: {model}")
        info = dict(model_sha256=digest, epochs=fit["epochs"], reused_from=str(path.relative_to(c.CACHE)),
                    pilot_registration=fit["registration"], source_registration=source_reg,
                    runs=fit["runs"], decisions=fit["decisions"],
                    unfinished=fit["unfinished"])
    elif model.exists():
        epochs = check_model(engine, model, registry, parent, cfg)
        info = dict(model_sha256=sha(model), epochs=epochs, recovered_checkpoint=model.name)
    else:
        return last
    if not inspect:
        controls(engine, cfg, last, workers)
        if source and not model.exists():
            directory.mkdir(parents=True, exist_ok=True)
            temp = model.with_suffix(".importing")
            shutil.copyfile(path, temp)
            if sha(temp) != digest:
                raise ValueError("Pilot checkpoint changed during import")
            temp.replace(model)
        save(reports / f"g{last:02}.json", dict(generation=last, parent_sha256=parent, registration=registry, **info))
    return last + 1


def legacy_trainer_active(script):
    # The already-running Windows coordinator predates the shared training lock.
    if os.name != "nt":
        return False
    from queue_watchdog import python_command_lines
    command = re.compile(r'(?:^|\s)"?' + re.escape(script.as_posix()) + r'"?\s+train(?:\s|$)', re.IGNORECASE)
    return any(command.search(line.replace("\\", "/")) for line in python_command_lines())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=16)
    parser.add_argument("--update-python", default=sys.executable)
    parser.add_argument("--check", action="store_true", help="only report the reusable training prefix")
    args = parser.parse_args()
    import gspo16 as engine
    engine.gt.torch.set_num_threads(1)
    cfg = engine.campaign.verified()
    if args.check:
        print(f"Reusable generations: {resume(engine, cfg, args.workers, inspect=True)}/{cfg['generations']}")
        return
    if legacy_trainer_active(engine.SELF):
        print("GSPO training is already running for this experiment.", flush=True)
        return
    with lock(engine.campaign.ROOT / "training.lock"):
        count = resume(engine, cfg, args.workers)
        print(f"Reusing {count}/{cfg['generations']} completed generations", flush=True)
        engine.train(args.workers, args.update_python)


if __name__ == "__main__":
    main()
