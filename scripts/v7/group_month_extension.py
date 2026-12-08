"""Continue GRPO and GSPO from the evaluated generation 16, one new 30-day schedule per update."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import os
from pathlib import Path
import subprocess
import sys
import time

from after_bp_planned_times import lock, read, save, sha
from group_month_inputs import OUT, ROOT, prepare

SELF = Path(__file__).resolve()
REPO = SELF.parents[2]
ARMS = ("grpo", "gspo")


def source_files(arm):
    return (REPO / "outputs/reports" / f"yr332_{arm}16",
            ROOT.parent / f"{arm}16" / arm)


def protocol():
    regs = {arm: sha(source_files(arm)[0] / "registration.json") for arm in ARMS}
    return dict(source_registrations=regs, months_sha256=sha(OUT / "months.json"),
                driver_sha256=sha(SELF), inputs_code_sha256=sha(SELF.with_name("group_month_inputs.py")),
                generations=[16, 17, 18], training_days_per_update=30, evaluation="same frozen development month",
                original_evaluations="complete both registered campaigns, including their reserved-month decisions")


def register_plan():
    result = prepare()
    with lock(ROOT / "plan.lock"):
        expected = protocol()
        path = OUT / "plan.json"
        if path.exists() and read(path) != expected:
            raise ValueError("Previously registered continuation plan changed")
        if not path.exists():
            save(path, expected)
    return result


def source_ready(arm):
    reports, _ = source_files(arm)
    summary = reports / "summary.json"
    if not summary.exists():
        return False
    result = read(summary)
    for key in ("development", "reserved"):
        if result[key] != read(reports / arm / f"{key}.json"):
            raise ValueError(f"Source {arm} {key} is inconsistent")
    return True


def configure(arm, *, register=False):
    engine = importlib.import_module(f"{arm}16")
    gt, c = engine.gt, engine.campaign
    gt.torch.set_num_threads(1)
    cfg = c.verified()
    if read(OUT / "plan.json") != protocol():
        raise ValueError("Model, inputs or implementation differ from the continuation plan")
    if not source_ready(arm):
        raise RuntimeError(f"{arm}: waiting for the original monthly evaluation")
    reports, models = source_files(arm)
    last = cfg["generations"]
    start = gt.model_at(models, last)
    old_reg, start_hash = sha(c.REG), sha(start)
    receipt = read(reports / arm / f"g{last-1:02}.json")
    original = read(reports / arm / "development.json")["development"]
    if (last != 16 or receipt["model_sha256"] != start_hash or receipt["registration"] != old_reg
            or receipt["parent_sha256"] != sha(gt.model_at(models, last - 1))
            or original["model"] != start_hash or original["registration"] != old_reg
            or original["manifest"] != cfg["development_sha256"] or original["sampling_seed"] is not None):
        raise ValueError("Original 30-day evaluation and final checkpoint do not match")
    if register:
        training_state(engine, start, arm, old_reg, receipt["parent_sha256"], cfg)
    selected = read(OUT / "months.json")["months"]
    if len(selected) != 2 or len({r["seed"] for r in selected}) != 2:
        raise ValueError("Expected two distinct training months")
    for row in selected:
        path = ROOT / "inputs" / str(row["seed"]) / "input.json"
        if sha(path) != row["info_sha256"] or read(path)["sha256"] != row["sha256"]:
            raise ValueError(f"Training month changed: {row['seed']}")
    extension = {k: cfg[k] for k in ("group_size", "lr", "epochs", "clip", "reference_kl", "score", "seed",
                                        "development_sha256", "frozen")}
    extension.update(arm=arm, parent_generation=last, start_sha256=start_hash, source_registration=old_reg,
                     training=[[r["seed"]] for r in selected], manifests={str(r["seed"]): r["sha256"] for r in selected},
                     driver_sha256=sha(SELF), inputs_code_sha256=sha(SELF.with_name("group_month_inputs.py")))
    registry = OUT / arm / "registration.json"
    if register and not registry.exists():
        save(registry, extension)
    if read(registry) != extension:
        raise ValueError(f"Changed continuation contract: {registry}")
    # Use the registered training and evaluation implementations in an isolated process.
    # model_at(0) now points to the exact generation-16 weights AND optimizer.
    c.BASE, c.REG = ROOT, registry
    gt.ROOT, gt.OUT, gt.ct.START = ROOT, OUT, start
    return engine, extension


def training_state(engine, path, arm, registry, parent, cfg):
    gt = engine.gt
    net, _, data = gt.ct.est.restore(path, device="cpu")
    state = data.get("group_optimizer", {})
    if (data.get("arm") != arm or data.get("registration") != registry or data.get("parent_sha256") != parent
            or not state.get("state") or len(data["group_stats"]) != cfg["epochs"]):
        raise ValueError(f"Unusable {arm} training checkpoint: {path}")
    adam = gt.torch.optim.Adam(gt.ct.est.policy_params(net), lr=cfg["lr"])
    adam.load_state_dict(state)
    if any(g["lr"] != cfg["lr"] for g in adam.param_groups):
        raise ValueError("Checkpoint learning rate changed")
    return data["group_stats"]


def completed(engine, cfg, arm, i):
    gt = engine.gt
    models = ROOT / arm
    model = gt.model_at(models, i + 1)
    report = OUT / arm / f"g{i:02}.json"
    if not (report.exists() or model.exists()):
        return False
    parent = sha(gt.model_at(models, i))
    reg = sha(engine.campaign.REG)
    stats = training_state(engine, model, arm, reg, parent, cfg)
    expected = dict(generation=i, parent_sha256=parent, model_sha256=sha(model), registration=reg, epochs=stats)
    if report.exists():
        row = read(report)
        if any(row[key] != value for key, value in expected.items()):
            raise ValueError(f"Invalid continuation receipt: {report}")
    else:
        # gt.update publishes a complete model atomically, just before gt.fit publishes its receipt.
        save(report, dict(**expected, recovered_after_update=True))
    return True


def run_child(python, command, arm, i, *extra):
    log = ROOT / arm / "logs" / f"{command}-{i}-{'-'.join(map(str, extra)) or 'main'}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf8") as stream:
        subprocess.run([python, "-X", "utf8", str(SELF), command, arm, str(i), *map(str, extra)],
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def evaluate(engine, cfg, arm, i):
    gt = engine.gt
    # Greedy development replay uses exactly the original evaluation schedule and clocks.
    gt.job(arm, i + 1, 0, -1, cfg)
    row = read(ROOT / arm / f"g{i+1:02}/0/-1/receipt.json")
    reports, _ = source_files(arm)
    original = read(reports / arm / "development.json")["development"]
    previous = original if i == 0 else read(OUT / arm / "after-new-month-1.json")["evaluation"]
    rule = read(engine.ct.CJ["out"] / "evaluation/rule.json")
    refs = dict(generation_16=original, previous=previous, rule=rule)
    if any((r["trucks"], r["ships"]) != (row["trucks"], row["ships"]) for r in refs.values()):
        raise ValueError("Development workloads differ")
    changes = {k: gt.deltas(row, r) if r["complete"] and row["complete"] else None for k, r in refs.items()}
    save(OUT / arm / f"after-new-month-{i+1}.json", dict(generation=17+i, new_training_days=30*(i+1),
         evaluation=row, changes=changes, training_input=cfg["training"][i][0]))


def run_arm(arm, workers, updater):
    engine, cfg = configure(arm, register=True)
    if (ROOT / arm / "theta-02.pt").exists() and not (ROOT / arm / "theta-01.pt").exists():
        raise ValueError("Missing first monthly update before the second checkpoint")
    for i, (seed,) in enumerate(cfg["training"]):
        if not completed(engine, cfg, arm, i):
            def sample(slot):
                run_child(sys.executable, "sample", arm, i, slot)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(sample, range(cfg["group_size"])))
            run_child(updater, "fit", arm, i)
            if not completed(engine, cfg, arm, i):
                raise RuntimeError("Update did not publish a checkpoint")
        evaluate(engine, cfg, arm, i)
        print(f"{arm}: finished evaluation after new month {i+1} ({seed})", flush=True)


def queue(workers, updater):
    status = ROOT / "queue.json"
    def stage(name, **details):
        save(status, dict(stage=name, pid=os.getpid(), workers=workers, at=time.strftime("%Y-%m-%d %H:%M:%S"), **details))
    with lock(ROOT / "queue.lock"):
        try:
            stage("waiting_for_original_evaluations")
            while not all(source_ready(arm) for arm in ARMS):
                time.sleep(45)
            stage("preparing_training_months")
            # Importing the replay engine binds global paths. Each arm runs in its own interpreter.
            subprocess.run([sys.executable, "-X", "utf8", str(SELF), "prepare"], check=True)
            for arm in ARMS:
                stage("continuing_training", arm=arm)
                subprocess.run([sys.executable, "-X", "utf8", str(SELF), "train", arm,
                                "--workers", str(workers), "--update-python", updater], check=True)
            stage("complete")
        except Exception as exc:
            stage("failed", reason=str(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "status", "queue", "train", "sample", "fit"))
    parser.add_argument("arm", choices=ARMS, nargs="?")
    parser.add_argument("numbers", nargs="*", type=int)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=4)
    parser.add_argument("--update-python", default=sys.executable)
    args = parser.parse_args()
    if args.command == "status":
        print({arm: source_ready(arm) for arm in ARMS}, read(ROOT / "queue.json") if (ROOT / "queue.json").exists() else None)
    elif args.command == "prepare":
        print(register_plan(), flush=True)
    elif args.command == "queue":
        queue(args.workers, args.update_python)
    elif args.arm is None:
        parser.error("method required")
    elif args.command == "train":
        with lock(ROOT / args.arm / "train.lock"):
            run_arm(args.arm, args.workers, args.update_python)
    else:
        engine, cfg = configure(args.arm)
        if not args.numbers or args.numbers[0] not in (0, 1):
            parser.error("expected training month index 0 or 1")
        i, *slots = args.numbers
        if args.command == "fit" and not slots:
            with lock(ROOT / args.arm / f"fit-{i}.lock"):
                if not completed(engine, cfg, args.arm, i):
                    engine.gt.fit(args.arm, i, cfg)
        elif args.command == "sample" and len(slots) == 1 and slots[0] in range(cfg["group_size"]):
            engine.gt.job(args.arm, i, cfg["training"][i][0], slots[0], cfg)
        else:
            parser.error("invalid sample slot or update arguments")


if __name__ == "__main__":
    main()
