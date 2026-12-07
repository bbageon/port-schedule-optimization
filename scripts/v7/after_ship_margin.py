"""Register, inspect or queue the matched development experiment after the ship-margin ES run."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from after_bp_planned_times import lock, save, sha

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parents[1]
FROZEN = REPO.parent / "yr332-flat-fa00b1f9"
CT = REPO / "outputs/reports/yr332_ship_margin_es"
CACHE = REPO / "build/yr332_joint_turnaround"
BASE = CACHE / "ship-margin-es"
ROOT = CACHE / "group-dispatch"
OUT = REPO / "outputs/reports/yr332_group_dispatch"
REG = OUT / "registration.json"
ARMS = ("grpo", "gspo")
VALIDATE = (0, 4, 8, 12, 16)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def contract():
    setup, plan = read(CT / "setup.json"), read(CT / "inputs.json")
    training, validation = plan["training"], plan["validation"]
    seeds = [s for group in training for s in group] + validation
    if (len(training) != 16 or any(len(g) != 3 for g in training) or len(validation) != 2
            or len(set(seeds)) != 50 or (training, validation) != (setup["training"], setup["validation"])):
        raise ValueError("CT training and validation manifest mismatch")
    start = sha(BASE / "models" / setup["start"])
    code = {name: sha(SCRIPTS / name) for name in (
        "after_ship_margin.py", "group_dispatch_training.py", "group_dispatch_objective.py",
        "ship_margin_es.py", "ship_margin_feature.py", "es_training.py", "policy_level_search.py",
        "after_bp_planned_times.py", "group_dispatch_reserved.py", "joint_es_training.py",
        "replication_reevaluation.py", "confirmation_judgment.py")}
    frozen = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=FROZEN, text=True).strip()
    if (start != setup["start_sha256"] or frozen != setup["frozen"]
            or code["ship_margin_feature.py"] != setup["feature_sha256"]
            or code["ship_margin_es.py"] != setup["script_sha256"]):
        raise ValueError("CT implementation or starting checkpoint changed")
    dev = read(FROZEN / "outputs/reports/yr332_joint_turnaround/test-input.json")
    plan_path = REPO / "outputs/reports/yr332_replication_reevaluation/months.json"
    reserved = read(plan_path)
    month_inputs = CACHE / "replication-reevaluation/months"
    return dict(start_sha256=start, frozen=frozen, code=code, training=training, validation=validation,
                manifests={str(s): read(BASE / "inputs" / str(s) / "input.json")["sha256"] for s in seeds},
                development_sha256=dev["sha256"], generations=16, group_size=32, centers_per_generation=3,
                lr=0.0003, epochs=2, clip=0.02, reference_kl=0, seed=332120700, methods=list(ARMS),
                score="truck_minutes + 67 * ship_minutes", validation_generations=list(VALIDATE),
                reserved_plan_sha256=sha(plan_path), reserved_inputs={str(m): read(month_inputs / str(m) /
                    "input.json")["sha256"] for m in reserved["judged"] + reserved["spares"]})


def verified():
    cfg = read(REG)
    if cfg != contract():
        raise RuntimeError("Registered code, model or inputs changed")
    return cfg


def predecessor():
    check = CT / "check.json"
    if check.exists() and not (read(check)["passed"] and read(check)["complete"]):
        raise RuntimeError("Ship-margin input check did not pass or did not finish")
    summary = CT / "summary.json"
    gate = CT / "development-gate.json"
    if not (check.exists() and summary.exists() and gate.exists()):
        return False
    report = read(summary)
    if "development_month" not in report or (read(gate)["both_shorter"] and "reserved_months" not in report):
        return False
    es = read(CT / "evaluation/es.json")
    if not es["complete"]:
        raise ValueError("Matched ES development run incomplete")
    last = read(CT / "generations/g15.json")["checkpoint_sha256"]
    meta = read(BASE / "test/es/configuration.json")
    if (last != sha(BASE / "models/theta-16.pt") or last != meta["checkpoint_sha256"]
            or meta["manifest_sha256"] != read(REG)["development_sha256"]):
        raise ValueError("ES evaluation belongs to a different model or month")
    return True


def queue(arm, workers, update_python):
    status = ROOT / arm / "queue.json"
    with lock(ROOT / arm / "queue.lock"):
        state = lambda stage, **extras: save(status, dict(stage=stage, at=time.strftime("%Y-%m-%d %H:%M:%S"),
                                                        pid=os.getpid(), workers=workers, update_python=update_python, **extras))
        try:
            verified()
            state("waiting_for_ct")
            while not predecessor():
                time.sleep(60)
            state("waiting_for_compute")
            subprocess.run([sys.executable, "-X", "utf8", str(SCRIPTS / "group_dispatch_training.py"),
                            "train", arm, "--workers", str(workers), "--update-python", update_python],
                           cwd=FROZEN, check=True)
            state("complete", result=str(OUT / arm / "comparison.json"))
        except Exception as exc:
            state("failed", error=str(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["register", "status", "queue"])
    parser.add_argument("arm", choices=ARMS, nargs="?", default="grpo")
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=16)
    parser.add_argument("--update-python", default=sys.executable)
    args = parser.parse_args()
    if args.command == "register":
        if REG.exists():
            verified()
        else:
            save(REG, contract())
        print(sha(REG))
    elif args.command == "status":
        verified()
        status = ROOT / args.arm / "queue.json"
        print(json.dumps(dict(predecessor_complete=predecessor(), queue=read(status) if status.exists() else None)))
    else:
        queue(args.arm, args.workers, args.update_python)
