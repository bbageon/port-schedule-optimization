"""YR-332-cx: the cr reserved months re-read with the literature's ways of handling unfinished work.

Post-hoc and report-only: the pre-registered cr verdict ('not replicated') is not changed. From the saved
ledgers of the three arms (rule, cj, rep) on each month it computes
  1. cut-at-day-35 means (what cr reported; a lower bound when work is left),
  2. common finished cohorts (Conway 1964): gate-in days 2..29 on which every arm finished every truck,
     and ships starting days 2..29 that every arm finished,
  3. restricted means (RMST, Royston & Parmar 2013): mean of min(time, tau) over all trucks entering days
     2..29 (tau = 24 h) and all ships starting days 2..29 (tau = 72 h); every such entity is observed for
     at least 6 days, so these are exact without any censoring correction,
  4. the unfinished counts (work in process at the end), reported apart from the means.

    python scripts/v7/unfinished_handling_reanalysis.py
"""
from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joint_es_training as jes  # noqa: E402

ROOT = Path("build/yr332_joint_turnaround/es-replication/r1")
OUT = Path("outputs/reports/yr332_unfinished_handling")
MONTHS = (12804801, 12904901, 13005001)
ARMS = ("rule", "cj", "rep")
WINDOW = range(2, 30)
TAU_TRUCK_S, TAU_SHIP_S = 24 * 3600., 72 * 3600.
WEIGHT = 67.


def load(month, arm, travel):
    folder = ROOT / "final-runs" / f"{month}-{arm}"
    trucks = [json.loads(x) for x in gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8")]
    for t in trucks:
        t["turn"] = t["seconds"] + travel[t["job"]]
    ships = json.loads((folder / "ships.json").read_text(encoding="utf8"))
    return trucks, ships


def weighted(truck_min_per, ship_h_per, n_trucks, n_ships):
    return truck_min_per * n_trucks + WEIGHT * ship_h_per * 60. * n_ships


def month_report(month):
    travel = jes.exit_travel(ROOT / "final" / str(month) / "month.json.gz")
    data = {a: load(month, a, travel) for a in ARMS}
    out = dict(unfinished={a: dict(trucks=sum(t["finish"] is None for t in tr), ships=sum(s["finish"] is None for s in sh))
                           for a, (tr, sh) in data.items()})
    # 1. cut at day 35, measurement window only
    cut = {}
    for a, (tr, sh) in data.items():
        w = [t for t in tr if t["day"] in WINDOW]
        ws = [s for s in sh if s["day"] in WINDOW]
        cut[a] = dict(turn_min=math.fsum(t["turn"] for t in w) / len(w) / 60.,
                      ship_h=math.fsum(s["seconds"] for s in ws) / len(ws) / 3600., trucks=len(w), ships=len(ws))
    out["cut_at_end"] = cut
    # 2. common finished cohorts
    days = [d for d in WINDOW if all(all(t["finish"] is not None for t in data[a][0] if t["day"] == d) for a in ARMS)]
    done_ships = set.intersection(*({s["ship"] for s in data[a][1] if s["finish"] is not None and s["day"] in WINDOW}
                                    for a in ARMS))
    cohort = {}
    for a, (tr, sh) in data.items():
        w = [t for t in tr if t["day"] in days]
        ws = [s for s in sh if s["ship"] in done_ships]
        cohort[a] = dict(turn_min=math.fsum(t["turn"] for t in w) / len(w) / 60. if w else None,
                         ship_h=math.fsum(s["seconds"] for s in ws) / len(ws) / 3600. if ws else None,
                         trucks=len(w), ships=len(ws))
    out["common_cohorts"] = dict(days=days, n_days=len(days), ships=len(done_ships), arms=cohort)
    # 3. restricted means
    rmst = {}
    for a, (tr, sh) in data.items():
        w = [t for t in tr if t["day"] in WINDOW]
        ws = [s for s in sh if s["day"] in WINDOW]
        rmst[a] = dict(turn_min=math.fsum(min(t["turn"], TAU_TRUCK_S) for t in w) / len(w) / 60.,
                       ship_h=math.fsum(min(s["seconds"], TAU_SHIP_S) for s in ws) / len(ws) / 3600.,
                       trucks_over_tau=sum(t["turn"] > TAU_TRUCK_S for t in w),
                       ships_over_tau=sum(s["seconds"] > TAU_SHIP_S for s in ws), trucks=len(w), ships=len(ws))
    out["restricted_means"] = rmst
    # relative weighted cost (policy vs rule) under each reading
    for key in ("cut_at_end", "common_cohorts", "restricted_means"):
        arms = out[key] if key != "common_cohorts" else out[key]["arms"]
        base = arms["rule"]
        if base["turn_min"] is None or base["ship_h"] is None:
            continue
        rule_w = weighted(base["turn_min"], base["ship_h"], base["trucks"], base["ships"])
        for a in ("cj", "rep"):
            x = arms[a]
            arms[a]["vs_rule"] = weighted(x["turn_min"], x["ship_h"], base["trucks"], base["ships"]) / rule_w - 1.
    return out


def main():
    report = {str(m): month_report(m) for m in MONTHS}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reanalysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf8")
    for m, r in report.items():
        print(m, "unfinished", r["unfinished"])
        for key in ("cut_at_end", "common_cohorts", "restricted_means"):
            arms = r[key] if key != "common_cohorts" else r[key]["arms"]
            extra = f" days {r[key]['n_days']} ships {r[key]['ships']}" if key == "common_cohorts" else ""
            print(f"  {key}{extra}:", {a: (None if v["turn_min"] is None else round(v["turn_min"], 1),
                                            None if v["ship_h"] is None else round(v["ship_h"], 2),
                                            None if "vs_rule" not in v else f"{100 * v['vs_rule']:+.2f}%")
                                        for a, v in arms.items()})


if __name__ == "__main__":
    main()
