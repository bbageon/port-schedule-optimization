"""Short paired GRPO/GSPO pilot. One shared generation, one independent continuous test week."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import after_ship_margin as campaign
import group_dispatch_training as gt
from group_dispatch_week_input import CANDIDATES, INFO, INPUT, OUT, ROOT, prepare

SELF = Path(__file__).resolve()
REG = OUT / "registration.json"
ARMS = ("start", "rule", "es1", "es16", "grpo", "gspo")
read, save, sha = campaign.read, campaign.save, campaign.sha


def register():
    base = campaign.verified()
    week = prepare()
    used = set()
    for seed in [s for group in base["training"] for s in group] + base["validation"]:
        used.update(d["seed"] for d in read(campaign.BASE / "inputs" / str(seed) / "input.json")["days"])
    if len(week["days"]) != 7 or any(d["seed"] in used for d in week["days"]):
        raise ValueError("Weekly test must be independent of the 3-day training and validation inputs")
    contract = dict(original_registration=sha(campaign.REG), generation=1, training=base["training"][0],
        group_size=base["group_size"], shared_samples=True, model_sha256=base["start_sha256"],
        es1_sha256=read(campaign.CT / "generations/g00.json")["checkpoint_sha256"],
        es16="frozen final checkpoint identified by CT generation 15 and development replay",
        sources={p.name: sha(p) for p in (SELF, SELF.with_name("group_dispatch_week_input.py"))},
        candidates=CANDIDATES, test=week, arms=ARMS, primary="weighted cost; complete pairs only",
        final_model_selection="fixed generation, no selection on week", cap_days_after_arrivals=5)
    contract = json.loads(json.dumps(contract))
    if REG.exists() and read(REG) != contract:
        raise ValueError("Weekly registration changed")
    if not REG.exists():
        save(REG, contract)
    return contract


def registration_id(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def model(arm, plan):
    if arm == "rule":
        return None
    if arm == "start":
        p, expected = gt.ct.START, plan["model_sha256"]
    elif arm in ("es1", "es16"):
        gen = 1 if arm == "es1" else 16
        p = campaign.BASE / "models" / f"theta-{gen:02}.pt"
        expected = read(campaign.CT / "generations" / f"g{gen-1:02}.json")["checkpoint_sha256"]
        if arm == "es1" and expected != plan["es1_sha256"]:
            raise ValueError("The registered ES first generation was replaced")
    else:
        p = ROOT / f"{arm}.pt"
        meta = read(OUT / f"fit-{arm}.json")
        if meta["registration"] != registration_id(plan):
            raise ValueError("Weekly candidate does not match the registered experiment")
        expected = meta["sha256"]
    if sha(p) != expected:
        raise ValueError(f"Checkpoint mismatch for {arm}")
    return p


def fit(arm, plan):
    cfg = read(campaign.REG)
    episodes = []
    unfinished = 0
    for seed in plan["training"]:
        folders = [campaign.ROOT / "grpo/g00" / str(seed) / str(i) for i in range(plan["group_size"])]
        rows = [read(f / "receipt.json") for f in folders]
        scores = gt.advantages([r["weighted"] for r in rows])
        unfinished += sum(not r["complete"] for r in rows)
        for slot, (folder, row, score) in enumerate(zip(folders, rows, scores, strict=True)):
            trace = folder / "actions.gz"
            if (row["model"] != plan["model_sha256"] or row["registration"] != plan["original_registration"]
                    or row["manifest"] != cfg["manifests"][str(seed)] or row["trace_sha256"] != sha(trace)
                    or row["sampling_seed"] != cfg["seed"] + 1000*seed + slot):
                raise ValueError(f"Unmatched shared sample {folder}")
            episodes.append((trace, row["choices"], score))
    target = ROOT / f"{arm}.pt"
    previous = OUT / f"fit-{arm}.json"
    if previous.exists():
        model(arm, plan)
        return
    stats = gt.update(model("start", plan), target, episodes, arm, cfg, gt.device_for("train", "cuda"))
    save(previous, dict(sha256=sha(target), registration=registration_id(plan), epochs=stats,
                        runs=len(episodes), decisions=sum(n for _, n, _ in episodes), unfinished=unfinished))


def evaluate(arm, plan):
    checkpoint = model(arm, plan)
    digest = sha(checkpoint) if checkpoint else None
    expected = dict(registration=registration_id(plan), model=digest, manifest=plan["test"]["sha256"])
    output, folder = OUT / f"week-{arm}.json", ROOT / "evaluations" / arm
    if output.exists():
        row = read(output)
        if any(row[k] != v for k, v in expected.items()):
            raise ValueError("Stale weekly evaluation")
        return
    if checkpoint is not None:
        row = gt.replay(folder, checkpoint, INFO, INPUT, None, gt.ct.est.pls.HORIZON)
    else:
        result = gt.ct.mcr.run("SPT_UNGUARDED", False, info_path=INFO, manifest_dir=INPUT, folder=folder)
        row = dict(**gt.ct.est.pls.costs(folder), complete=result["complete"],
                   unfinished_trucks=sum(r["finish"] is None for r in result["trucks"]),
                   unfinished_ships=sum(r["finish"] is None for r in result["ships"]))
    if (row["trucks"], row["ships"]) != (plan["test"]["trucks"], plan["test"]["ships"]):
        raise ValueError("Wrong seven-day truck or vessel denominator")
    save(output, dict(row, **expected))


def summarize(plan):
    rows = {arm: read(OUT / f"week-{arm}.json") for arm in ARMS}
    if any(r["manifest"] != plan["test"]["sha256"] or r["registration"] != registration_id(plan)
           for r in rows.values()):
        raise ValueError("Weekly results belong to different registrations")
    pairs = {a: {b: gt.deltas(rows[a], rows[b]) if rows[a]["complete"] and rows[b]["complete"] else None
                 for b in ARMS if a != b} for a in campaign.ARMS}
    save(OUT / "comparison.json", dict(registration=registration_id(plan), results=rows, differences=pairs,
         scope="one week, one generation per candidate; ES1 budget-matched, ES16 operational reference"))


def launch(cmd, log):
    log.parent.mkdir(exist_ok=True, parents=True)
    with log.open("a", encoding="utf8") as stream:
        subprocess.run(cmd, cwd=campaign.FROZEN, stdout=stream, stderr=subprocess.STDOUT, check=True)


def queue(workers, updater):
    status = ROOT / "queue.json"
    def stage(value, **kw):
        save(status, dict(stage=value, pid=os.getpid(), at=time.strftime("%Y-%m-%d %H:%M:%S"), **kw))
    with campaign.lock(ROOT / "queue.lock"), campaign.lock(campaign.ROOT / "grpo/queue.lock"):
        try:
            plan = register()
            save(campaign.ROOT / "grpo/queue.json", dict(stage="superseded_by_week_pilot", status=str(status)))
            stage("waiting_for_ct", workers=workers)
            while not campaign.predecessor():
                time.sleep(60)
            with campaign.lock(campaign.ROOT / "training.lock", wait=True):
                plan = register()
                stage("shared_rollouts")
                def sample(pair):
                    seed, slot = pair
                    launch([sys.executable, "-X", "utf8", str(gt.SELF), "job", "grpo", "0", str(seed), str(slot)],
                           ROOT / "logs" / f"sample-{seed}-{slot}.log")
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    list(pool.map(sample, [(s, i) for s in plan["training"] for i in range(plan["group_size"])]))
                for arm in campaign.ARMS:
                    stage("training", arm=arm)
                    launch([updater, "-X", "utf8", str(SELF), "fit", arm], ROOT / "logs" / f"fit-{arm}.log")
                stage("weekly_evaluation")
                def test(arm):
                    launch([sys.executable, "-X", "utf8", str(SELF), "evaluate", arm],
                           ROOT / "logs" / f"week-{arm}.log")
                with ThreadPoolExecutor(max_workers=min(workers, len(ARMS))) as pool:
                    list(pool.map(test, ARMS))
                summarize(plan)
            stage("complete")
        except Exception as exc:
            stage("failed", reason=str(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["register", "queue", "status", "fit", "evaluate"])
    parser.add_argument("arm", choices=ARMS, nargs="?")
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=16)
    parser.add_argument("--update-python", default=sys.executable)
    args = parser.parse_args()
    gt.torch.set_num_threads(1)
    if args.command == "register":
        print(registration_id(register()))
    elif args.command == "queue":
        queue(args.workers, args.update_python)
    elif args.command == "status":
        print(json.dumps(read(ROOT / "queue.json") if (ROOT / "queue.json").exists() else None))
    elif args.command == "fit" and args.arm in campaign.ARMS:
        fit(args.arm, read(REG))
    elif args.command == "evaluate" and args.arm:
        evaluate(args.arm, read(REG))
    else:
        parser.error("a valid method is required")
