"""Workload validity check for the v7 manuscript (YR-332-cq, user question 2026-12-10).

Compares the synthetic 30-day test scenarios A-C with the external anchors recorded in
configs/anchors/external_anchors_v1.json. Descriptive only: no simulation is run.

Inputs (stored, untracked): build/yr332_joint_turnaround/confirmation/<seed>/month.json.gz and
runs/<seed>-<arm>/progress.json. Output: docs/paper/v7/workload-validity-check.json

    python scripts/paper/v7_workload_validity_check.py
"""
from __future__ import annotations

import collections
import gzip
import json
import statistics as st
from pathlib import Path

ROOT = Path("build/yr332_joint_turnaround/confirmation")
RUNS = Path("outputs/reports/yr332_confirmation/runs")
SCENARIOS = {"A": 12304301, "B": 12404401, "C": 12504501}
SLOTS = 21 * 1440                       # 21 blocks x (24 bays x 10 rows x 6 tiers)
# Day keys in the run results are 0-based (key 0 = first day). The judge used range(2, 30), i.e. the
# 3rd-30th day; the registered text "days 2-29" with day 1 as warm-up and day 30 as cool-down
# (src/yard_rl/v7/stage/month.py) means 0-based keys 1-28. Both are reported.
JUDGED = range(2, 30)
INTENDED = range(1, 29)
ANCHORS = Path("configs/anchors/external_anchors_v1.json")
OUT = Path("docs/paper/v7/workload-validity-check.json")


def window_recount(seed: int) -> dict:
    """Days on which the trained policy's mean truck time beat SPT, under both windows."""
    es = json.loads((RUNS / f"{seed}-es.json").read_text(encoding="utf8"))["days"]
    rule = json.loads((RUNS / f"{seed}-rule.json").read_text(encoding="utf8"))["days"]
    out = {}
    for name, win in (("judged_0based_2_29", JUDGED), ("intended_0based_1_28", INTENDED)):
        diff = [es[str(d)]["turn_min"] / es[str(d)]["trucks"] - rule[str(d)]["turn_min"] / rule[str(d)]["trucks"]
                for d in win]
        loads = collections.Counter(rule[str(d)]["trucks"] for d in win)
        out[name] = dict(days=len(diff), es_lower=sum(x < 0 for x in diff),
                         days_by_load=dict(sorted(loads.items())))
    return out


def scenario(seed: int) -> dict:
    doc = json.load(gzip.open(ROOT / str(seed) / "month.json.gz", "rt", encoding="utf8"))
    src = {s["container"]: s for s in doc["sources"]}
    flows = collections.Counter(e["flow"] for e in doc["schedule"])
    loads = [c for rows in doc["vessels_by_day"].values() for r in rows if r["work"] == "LOAD" for c in r["targets"]]
    discharges = sum(1 for s in doc["sources"] if s["source_kind"] == "VESSEL_DISCHARGE")
    pickup_origin = collections.Counter(src[e["target"]]["source_kind"] for e in doc["schedule"] if e["flow"] == "GATE_OUT")
    load_origin = collections.Counter(src[c]["source_kind"] for c in loads)
    sizes = collections.Counter(s["size"] for s in doc["sources"])
    days = [d["load"] for d in doc["days"] if d["index"] in JUDGED]
    trucks, vessel_moves = sum(flows.values()), discharges + len(loads)
    out = dict(trucks=trucks, vessel_moves=vessel_moves, trucks_per_vessel_move=round(trucks / vessel_moves, 3),
               truck_share_of_crane_jobs=round(trucks / (trucks + vessel_moves), 3),
               pickup_share=round(flows["GATE_OUT"] / trucks, 3),
               pickup_origin={k: dict(n=n, share=round(n / flows["GATE_OUT"], 3)) for k, n in pickup_origin.most_common()},
               load_origin={k: dict(n=n, share=round(n / len(loads), 3)) for k, n in load_origin.most_common()},
               ft40_share=round(sizes["FT40"] / sum(sizes.values()), 3),
               measured_days_by_load=dict(sorted(collections.Counter(days).items())),
               window_recount=window_recount(seed))
    for arm in ("rule", "es"):
        daily = json.loads((ROOT / "runs" / f"{seed}-{arm}" / "progress.json").read_text(encoding="utf8"))["daily"]
        by_k = {r["day"]: r for r in daily}          # progress record k = stock at the end of day key k-1
        occ = [by_k[d + 1]["cargo"]["physical_inventory"] / SLOTS for d in JUDGED]
        fullest = max(max(by_k[d + 1]["blocks"].values()) for d in JUDGED) / 1440
        out[f"occupancy_{arm}"] = dict(start=round(by_k[0]["cargo"]["physical_inventory"] / SLOTS, 4),
                                       measured_mean=round(st.mean(occ), 4), measured_min=round(min(occ), 4),
                                       measured_max=round(max(occ), 4), fullest_block_max=round(fullest, 4),
                                       midnights_at_or_above_0524=sum(x >= 0.524 for x in occ),
                                       midnights_at_or_above_060=sum(x >= 0.60 for x in occ))
    return out


def main():
    anchors = json.loads(ANCHORS.read_text(encoding="utf8"))["anchors"]
    rows = {name: scenario(seed) for name, seed in SCENARIOS.items()}
    trucks = sum(r["trucks"] for r in rows.values())
    vessel = sum(r["vessel_moves"] for r in rows.values())
    occ = [r["occupancy_rule"]["measured_mean"] for r in rows.values()]
    days = collections.Counter()
    for r in rows.values():
        days.update({int(k): v for k, v in r["measured_days_by_load"].items()})
    pooled = dict(trucks_per_day=round(trucks / 90, 1), trucks_per_hour=round(trucks / 90 / 24, 1),
                  vessel_moves_per_day=round(vessel / 90, 1), vessel_moves_per_hour=round(vessel / 90 / 24, 1),
                  truck_share_of_crane_jobs=round(trucks / (trucks + vessel), 3),
                  occupancy_rule_measured_mean=round(st.mean(occ), 4),
                  measured_days_by_load=dict(sorted(days.items())),
                  measured_days_at_or_below_5000=sum(v for k, v in days.items() if k <= 5000))
    ref = {k: dict(observed_range=anchors[k]["observed_range"], unit=anchors[k]["unit"], status=anchors[k]["status"])
           for k in ("truck_arrival_rate", "initial_yard_occupancy", "vessel_workload", "truck_turn_time")}
    OUT.write_text(json.dumps(dict(schema="v7-workload-validity-check-v1", scenarios=rows, pooled=pooled,
                                   anchors=ref, anchors_file=str(ANCHORS)), ensure_ascii=False, indent=1),
                   encoding="utf8")
    print(json.dumps(pooled, ensure_ascii=False))
    for k, r in rows.items():
        print(k, r["trucks_per_vessel_move"], r["pickup_origin"]["GATE_IN"]["share"], r["occupancy_rule"])


if __name__ == "__main__":
    main()
