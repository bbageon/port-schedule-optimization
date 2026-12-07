"""Run the registered week in a four-worker lane alongside the ship-margin ES experiment."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import os
from pathlib import Path
import sys
import time

import group_dispatch_week as week

WORKERS = 4
EARLY_ARMS = tuple(a for a in week.ARMS if a != "es16")


def pool(commands):
    """Submit up to four jobs, and stop submitting if a child fails."""
    jobs = iter(commands)
    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        active = set()
        while True:
            while len(active) < WORKERS:
                job = next(jobs, None)
                if job is None:
                    break
                cmd, log = job
                active.add(executor.submit(week.launch, cmd, log))
            if not active:
                return
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()


def final_es_ready():
    campaign = week.campaign
    result = campaign.CT / "evaluation/es.json"
    if not result.exists():
        return False
    if not week.read(result)["complete"]:
        raise ValueError("ES development replay incomplete")
    model = week.model("es16", None)
    meta = week.read(campaign.BASE / "test/es/configuration.json")
    if (meta["checkpoint_sha256"] != week.sha(model) or
            meta["manifest_sha256"] != week.read(campaign.REG)["development_sha256"]):
        raise ValueError("The ES development replay used another checkpoint or month")
    return True


def early_report(plan):
    rows = {a: week.read(week.OUT / f"week-{a}.json") for a in EARLY_ARMS}
    registry = week.registration_id(plan)
    if any(r["registration"] != registry or r["manifest"] != plan["test"]["sha256"] for r in rows.values()):
        raise ValueError("Mixed weekly receipts")
    pairs = {a: {b: week.gt.deltas(rows[a], rows[b]) if rows[a]["complete"] and rows[b]["complete"] else None
                 for b in EARLY_ARMS if b != a} for a in week.campaign.ARMS}
    week.save(week.OUT / "comparison-es1.json", dict(registration=registry, results=rows, differences=pairs,
              scope="one training generation and one week; mature ES comparison follows separately"))


def run(updater):
    campaign = week.campaign
    logs = week.ROOT / "logs"
    status = week.ROOT / "queue.json"
    def stage(value, **kw):
        week.save(status, dict(stage=value, workers=WORKERS, pid=os.getpid(), mode="parallel",
                               at=time.strftime("%Y-%m-%d %H:%M:%S"), **kw))

    with (campaign.lock(week.ROOT / "queue.lock"), campaign.lock(campaign.ROOT / "grpo/queue.lock"),
          campaign.lock(campaign.ROOT / "training.lock")):
        try:
            plan = week.register()
            check = week.read(campaign.CT / "check.json")
            if not (check["complete"] and check["passed"]):
                raise ValueError("The ship-margin input check must pass")
            week.model("es1", plan)
            stage("shared_rollouts", scheduled=len(plan["training"]) * plan["group_size"])
            pool(([sys.executable, "-X", "utf8", str(week.gt.SELF), "job", "grpo", "0", str(seed), str(i)],
                  logs / f"sample-{seed}-{i}.log") for seed in plan["training"] for i in range(plan["group_size"]))
            for arm in campaign.ARMS:
                stage("training", arm=arm)
                week.launch([updater, "-X", "utf8", str(week.SELF), "fit", arm], logs / f"fit-{arm}.log")
            stage("weekly_evaluation")
            pool(([sys.executable, "-X", "utf8", str(week.SELF), "evaluate", arm],
                  logs / f"week-{arm}.log") for arm in EARLY_ARMS)
            early_report(plan)
            stage("waiting_for_es16", early_result="comparison-es1.json")
            while not final_es_ready():
                time.sleep(60)
            stage("weekly_evaluation", arm="es16")
            week.launch([sys.executable, "-X", "utf8", str(week.SELF), "evaluate", "es16"], logs / "week-es16.log")
            week.summarize(plan)
            stage("complete")
        except Exception as exc:
            stage("failed", reason=str(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-python", type=Path, required=True)
    args = parser.parse_args()
    if not args.update_python.is_file():
        parser.error("GPU Python executable is missing")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    week.gt.torch.set_num_threads(1)
    run(str(args.update_python.resolve()))
