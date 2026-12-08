"""Two fresh, policy-independent 30-day training schedules for the post-evaluation updates."""
import gzip
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import after_ship_margin as campaign
from after_bp_planned_times import lock, read, save, sha

ROOT = campaign.CACHE / "group-month-extension"
OUT = campaign.REPO / "outputs/reports/yr332_group_month_extension"
CANDIDATES = tuple(26_408_017 + 100_000 * i for i in range(40))


def day_keys(info):
    return {info["seed"], *(d["seed"] for d in info["days"])}


def used_keys():
    previous = campaign.REPO / "outputs/reports"
    cfg = read(previous / "yr332_gspo16/registration.json")
    other = read(previous / "yr332_grpo16/registration.json")
    if any(cfg[k] != other[k] for k in ("training", "validation", "manifests", "reserved_inputs", "development_sha256")):
        raise ValueError("Original arms have different schedules")
    infos = [read(campaign.BASE / "inputs" / seed / "input.json") for seed in cfg["manifests"]]
    infos += [read(campaign.FROZEN / "outputs/reports/yr332_joint_turnaround/test-input.json"),
              read(previous / "yr332_group_dispatch/week-pilot/registration.json")["test"]]
    keys = set().union(*(day_keys(info) for info in infos))
    # Include all candidates (even the spares and the previously rejected test months).
    plan = read(previous / "yr332_replication_reevaluation/months.json")
    for seed in [*(r["seed"] for r in plan["candidates"]), *plan["used_months"].values()]:
        keys.update(seed + 1_000 * d for d in range(31))
    return keys


def prepare():
    import group_dispatch_training as gt
    from month_feasibility import check
    from yard_rl.v7.stage.initial_stock import InitialStockError
    from yard_rl.v7.stage.month import plan_month

    with lock(ROOT / "inputs.lock"):
        used = used_keys()
        accepted, attempts = [], []
        for seed in CANDIDATES:
            days = plan_month(seed, n_days=30)
            plan = dict(seed=seed, days=[d.as_dict() for d in days])
            if day_keys(plan) & used:
                raise ValueError(f"Training/test schedule overlap: {seed}")
            directory = ROOT / "inputs" / str(seed)
            directory.mkdir(exist_ok=True, parents=True)
            info, rejection = directory / "input.json", directory / "rejected.json"
            if not info.exists() and not rejection.exists():
                with TemporaryDirectory(dir=directory) as scratch:
                    path = Path(scratch) / "month.json.gz"
                    try:
                        stamp = gt.ct.est.build(seed, days, path)
                    except InitialStockError:
                        save(rejection, dict(seed=seed, reason="initial stock"))
                    else:
                        with gzip.open(path, "rt", encoding="utf8") as stream:
                            doc = json.load(stream)
                        capacity = check(doc)
                        if capacity["ok"]:
                            if len(doc["schedule"]) != sum(d.load for d in days):
                                raise ValueError("Unexpected monthly truck count")
                            ships = {r["ship"] for rows in doc["vessels_by_day"].values() for r in rows}
                            path.replace(directory / path.name)
                            save(info, dict(**plan, **stamp, capacity=capacity, trucks=len(doc["schedule"]), ships=len(ships)))
                        else:
                            save(rejection, dict(seed=seed, reason="capacity", capacity=capacity))
                        del doc
            if rejection.exists():
                attempts.append(read(rejection))
                continue
            row = read(info)
            if row["days"] != plan["days"] or row["seed"] != seed or sha(directory / row["path"]) != row["sha256"]:
                raise ValueError(f"Invalid saved extension input: {seed}")
            accepted.append(dict(seed=seed, sha256=row["sha256"], info_sha256=sha(info),
                                 trucks=row["trucks"], ships=row["ships"]))
            used.update(day_keys(plan))
            if len(accepted) == 2:
                result = dict(months=accepted, rejected=attempts)
                target = OUT / "months.json"
                if target.exists() and read(target) != result:
                    raise ValueError("Previously selected monthly inputs changed")
                save(target, result)
                return result
        raise ValueError("Too few feasible new months in the registered candidate list")


if __name__ == "__main__":
    print(prepare(), flush=True)
