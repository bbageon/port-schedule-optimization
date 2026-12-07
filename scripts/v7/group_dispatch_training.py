"""Matched GRPO/GSPO training and deterministic evaluation; queue via after_ship_margin.py."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gzip
import os
from pathlib import Path
import subprocess
import sys
import time

import after_ship_margin as campaign

# The original ES replay resolves manifests and frozen modules relative to its working directory.
os.chdir(campaign.FROZEN)
import ship_margin_es as ct
import torch
from crane_devices import device_for
from group_dispatch_objective import TraceWriter, advantages, fit_epoch
from group_dispatch_reserved import paired_months

ROOT, OUT = campaign.ROOT, campaign.OUT
read, save, sha = campaign.read, campaign.save, campaign.sha
SELF = Path(__file__).resolve()


def model_at(directory, gen):
    return ct.START if gen == 0 else directory / f"theta-{gen:02}.pt"


def replay(folder, model, info, manifests, rng, horizon):
    """None for rng executes the frozen greedy policy, including the new ship-margin feature."""
    folder.mkdir(parents=True, exist_ok=True)
    ct.smf.install(ct.mcr)
    ct.smf.registry.clear()
    trace = folder / "actions.gz"
    tmp = trace.with_suffix(".partial")
    with gzip.open(tmp, "wb", compresslevel=1) if rng is not None else nullcontext(None) as stream:
        writer = TraceWriter(stream) if rng is not None else None

        def factory(net, **kwargs):
            resolver = ct.est.NoWaitPromotionResolver(net, **kwargs)
            if writer is not None:
                resolver.collect = True
                resolver.collect_until = float("inf")
                resolver.samples = writer
            return resolver

        start = time.monotonic()
        result = ct.mcr.run("trained", False, info_path=info, manifest_dir=manifests, folder=folder,
                            checkpoint=model, horizon=horizon, stochastic=rng is not None, sample_seed=rng or 0,
                            resolver_factory=factory, inference_device="cpu")
        if writer is not None:
            writer.flush()
            if writer.count != result["resolver"].nontrivial:
                raise ValueError("Not every stochastic dispatch was recorded")
    if writer is not None:
        tmp.replace(trace)
    return dict(**ct.est.pls.costs(folder), choices=writer.count if writer else None,
                complete=result["complete"], seconds=time.monotonic()-start,
                unfinished_trucks=sum(r["finish"] is None for r in result["trucks"]),
                unfinished_ships=sum(r["finish"] is None for r in result["ships"]),
                manifest=read(info)["sha256"], model=sha(model), sampling_seed=rng,
                trace_sha256=sha(trace) if writer else None)


def job(arm, gen, seed, slot, cfg):
    folder = ROOT / arm / f"g{gen:02}" / str(seed) / str(slot)
    checkpoint = model_at(ROOT / arm, gen)
    if seed == 0:
        dev = ct.est.setting(False)
        info, manifests, horizon = dev["test"], dev["manifests"], dev["horizon"]
        expected = cfg["development_sha256"]
    else:
        manifests = campaign.BASE / "inputs" / str(seed)
        info, horizon = manifests / "input.json", ct.est.pls.HORIZON
        expected = cfg["manifests"][str(seed)]
    if read(info)["sha256"] != expected:
        raise ValueError("Unregistered input")
    rng = None if slot < 0 else cfg["seed"] + seed*1000 + slot
    receipt = folder / "receipt.json"
    if receipt.exists():
        row = read(receipt)
        if (row["model"] != sha(checkpoint) or row["manifest"] != expected or row["sampling_seed"] != rng
                or row["registration"] != sha(campaign.REG)
                or (rng is not None and row["trace_sha256"] != sha(folder / "actions.gz"))):
            raise ValueError(f"Stale rollout: {receipt}")
        return
    row = replay(folder, checkpoint, info, manifests, rng, horizon)
    save(receipt, dict(**row, registration=sha(campaign.REG)))


def update(model, target, episodes, method, cfg, device):
    net, _, template = ct.est.restore(model, device=device)
    params = ct.est.policy_params(net)
    optimizer = torch.optim.Adam(params, lr=cfg["lr"])
    if "group_optimizer" in template:
        optimizer.load_state_dict(template["group_optimizer"])
    stats = [fit_epoch(net, optimizer, episodes, method, cfg["clip"], check_behavior=(epoch == 0))
             for epoch in range(cfg["epochs"])]
    template.update(state_dict={k: v.detach().cpu() for k, v in net.state_dict().items()},
                    arm=method, group_optimizer=optimizer.state_dict(), group_stats=stats,
                    registration=sha(campaign.REG), parent_sha256=sha(model))
    temp = target.with_suffix(".partial")
    torch.save(template, temp)
    temp.replace(target)
    return stats


def fit(arm, gen, cfg):
    directory = ROOT / arm
    episodes, summaries = [], []
    current, target = model_at(directory, gen), model_at(directory, gen+1)
    model_hash, registry = sha(current), sha(campaign.REG)
    for seed in cfg["training"][gen]:
        folders = [directory / f"g{gen:02}" / str(seed) / str(i) for i in range(cfg["group_size"])]
        rows = [read(f / "receipt.json") for f in folders]
        costs = [r["weighted"] for r in rows]
        for i, (row, f, adv) in enumerate(zip(rows, folders, advantages(costs), strict=True)):
            trace = f / "actions.gz"
            if (row["model"] != model_hash or row["registration"] != registry
                    or row["manifest"] != cfg["manifests"][str(seed)] or row["trace_sha256"] != sha(trace)
                    or row["sampling_seed"] != cfg["seed"] + seed*1000 + i):
                raise ValueError(f"Incompatible training trace: {f}")
            episodes.append((trace, row["choices"], adv))
        summaries.append(dict(seed=seed, low=min(costs), high=max(costs),
                              unfinished=sum(not r["complete"] for r in rows),
                              decisions=sum(r["choices"] for r in rows)))
    device = device_for("train", "cuda" if torch.cuda.is_available() else "cpu")
    start = time.monotonic()
    stats = update(current, target, episodes, arm, cfg, device)
    save(OUT / arm / f"g{gen:02}.json", dict(generation=gen, groups=summaries, epochs=stats,
         model_sha256=sha(target), parent_sha256=model_hash, registration=registry,
         device=device, seconds=time.monotonic()-start))


def deltas(row, base):
    return dict(cost_pct=100*(row["weighted"]/base["weighted"]-1),
                truck_minutes=row["truck_minutes"]/row["trucks"] - base["truck_minutes"]/base["trucks"],
                vessel_hours=(row["ship_minutes"]/row["ships"] - base["ship_minutes"]/base["ships"])/60)


def compare(arm, cfg):
    validation = {}
    for g in cfg["validation_generations"]:
        validation[g] = []
        for seed in cfg["validation"]:
            row = read(ROOT / arm / f"g{g:02}" / str(seed) / "-1/receipt.json")
            es = read(ct.OUT / "runs" / f"{seed}-final-{g:02}.json")
            if es["model_sha256"] != sha(ct.ROOT / "models" / f"theta-{g:02}.pt"):
                raise ValueError("Validation ES checkpoint mismatch")
            if row["manifest"] != cfg["manifests"][str(seed)] or (g == 0 and
                    any(abs(v) > 1e-7 for v in deltas(row, es).values())):
                raise ValueError("Initial greedy policy or validation input did not reproduce ES")
            validation[g].append(dict(seed=seed, vs_es=deltas(row, es), complete=row["complete"] and es["complete"]))
    row = read(ROOT / arm / "g16/0/-1/receipt.json")
    refs = dict(es=read(ct.OUT / "evaluation/es.json"), rule=read(ct.CJ["out"] / "evaluation/rule.json"))
    comparisons = {}
    for name, base in refs.items():
        if (row["trucks"], row["ships"]) != (base["trucks"], base["ships"]):
            raise ValueError("Development workload mismatch")
        d = deltas(row, base)
        valid = row["complete"] and base["complete"]
        comparisons[name] = dict(**d, both_shorter=valid and max(d["truck_minutes"], d["vessel_hours"]) < 0,
                                 lower_cost=valid and d["cost_pct"] < 0, complete=valid)
    report = dict(method=arm, registration=sha(campaign.REG), validation=validation, development=row,
                  development_vs=comparisons, reference=refs, scope="one training seed per method")
    save(OUT / arm / "development.json", report)
    report["reserved"] = paired_months(arm, model_at(ROOT / arm, cfg["generations"]), cfg, comparisons["rule"])
    save(OUT / arm / "comparison.json", report)


def train(arm, workers, updater, cfg):
    if not campaign.predecessor():
        raise RuntimeError("CT has not finished")
    directory = ROOT / arm
    for g in range(cfg["generations"]+1):
        receipt = OUT / arm / f"g{g:02}.json"
        if receipt.exists():
            r = read(receipt)
            if (r["model_sha256"] != sha(model_at(directory, g+1)) or r["parent_sha256"] != sha(model_at(directory, g))
                    or r["registration"] != sha(campaign.REG)):
                raise ValueError("Invalid saved generation")
            continue
        jobs = []
        if g in cfg["validation_generations"]:
            jobs += [(s, -1) for s in cfg["validation"]]
        if g < cfg["generations"]:
            jobs += [(s, i) for s in cfg["training"][g] for i in range(-1, cfg["group_size"])]
        else:
            jobs.append((0, -1))

        def run(pair):
            seed, slot = pair
            path = directory / "logs" / f"{g}-{seed}-{slot}.log"
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("a", encoding="utf8") as log:
                subprocess.run([sys.executable, "-X", "utf8", str(SELF), "job", arm, str(g), str(seed), str(slot)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(run, jobs))
        if g == 0:
            for seed in cfg["validation"]:
                row = read(directory / "g00" / str(seed) / "-1/receipt.json")
                base = read(ct.OUT / "runs" / f"{seed}-final-00.json")
                if row["complete"] != base["complete"] or any(abs(v)>1e-7 for v in deltas(row, base).values()):
                    raise ValueError(f"Greedy start mismatch on {seed}")
        if g < cfg["generations"]:
            subprocess.run([updater, "-X", "utf8", str(SELF), "fit", arm, str(g)], check=True)
    compare(arm, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["job", "fit", "train"])
    parser.add_argument("arm", choices=campaign.ARMS)
    parser.add_argument("numbers", type=int, nargs="*")
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=16)
    parser.add_argument("--update-python", default=sys.executable)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "train":
        with campaign.lock(ROOT / "training.lock", wait=True):
            status = ROOT / args.arm / "queue.json"
            if status.exists():
                save(status, dict(read(status), stage="training", trainer_pid=os.getpid()))
            train(args.arm, args.workers, args.update_python, campaign.verified())
    elif args.command == "job":
        job(args.arm, *args.numbers, read(campaign.REG))
    else:
        fit(args.arm, *args.numbers, campaign.verified())
