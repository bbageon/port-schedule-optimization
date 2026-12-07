"""Prepare one independent seven-day input, without consulting any policy scores."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import group_dispatch_training as gt
from month_feasibility import check
from yard_rl.v7.stage.initial_stock import InitialStockError
from yard_rl.v7.stage.month import plan_month


ROOT = gt.ROOT / "week-pilot"
OUT = gt.OUT / "week-pilot"
INPUT = ROOT / "input"
INFO = INPUT / "input.json"
# A fixed order and an input-only eligibility rule, independent of model outcomes.
CANDIDATES = tuple(17120701 + 100000*i for i in range(12))


def prepare():
    if INFO.exists():
        info = gt.read(INFO)
        if gt.sha(INPUT / info["path"]) != info["sha256"]:
            raise ValueError("The saved week input changed")
        return info
    INPUT.mkdir(parents=True, exist_ok=True)
    attempts = []
    for seed in CANDIDATES:
        days = plan_month(seed, n_days=7)
        with TemporaryDirectory(dir=INPUT) as tmp:
            manifest = Path(tmp) / "week.json.gz"
            try:
                stamp = gt.ct.est.build(seed, days, manifest)
            except InitialStockError:
                attempts.append(dict(seed=seed, outcome="unbuildable"))
                continue
            with gzip.open(manifest, "rt", encoding="utf8") as stream:
                document = json.load(stream)
            capacity = check(document)
            attempts.append(dict(seed=seed, capacity=capacity))
            if not capacity["ok"]:
                continue
            if len(document["schedule"]) != sum(d.load for d in days):
                raise ValueError("Weekly arrivals disagree with the load plan")
            calls = {r["ship"] for rows in document["vessels_by_day"].values() for r in rows}
            info = dict(**stamp, seed=seed, days=[d.as_dict() for d in days],
                        trucks=len(document["schedule"]), ships=len(calls), attempts=attempts)
            manifest.replace(INPUT / manifest.name)
        gt.save(INFO, info)
        return info
    raise ValueError(f"No feasible weekly workload among preregistered candidates: {attempts}")


if __name__ == "__main__":
    info = prepare()
    print(info["seed"], info["sha256"], info["trucks"], info["ships"])
