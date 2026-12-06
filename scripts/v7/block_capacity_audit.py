"""YR-332-cu: is a full yard block planned by the month input, or caused by delays while running?

For every stored month input: the planned stock curve of each block (initial stock + planned arrivals
- planned departures, in time order) and its peak, beside the actual midnight stock of every saved run.
Pre-registered rule (cu spec): planned peak >= 1,440 slots -> input cause; planned peak below 1,440 but
the actual stock reaches 1,440 -> execution delay. No simulation is run.

    python scripts/v7/block_capacity_audit.py
"""
from __future__ import annotations

import collections
import gzip
import json
from pathlib import Path

CAP = 1440                                  # 24 bays x 10 rows x 6 tiers
DAY = 86400.
BUILD = Path("build/yr332_joint_turnaround")
MONTHS = {  # month -> (input folder, runs folder, arms)
    12304301: (BUILD / "confirmation" / "12304301", BUILD / "confirmation" / "runs", ("rule", "start", "es", "es-sampled")),
    12404401: (BUILD / "confirmation" / "12404401", BUILD / "confirmation" / "runs", ("rule", "start", "es", "es-sampled")),
    12504501: (BUILD / "confirmation" / "12504501", BUILD / "confirmation" / "runs", ("rule", "start", "es", "es-sampled")),
    12804801: (BUILD / "es-replication/r1/final/12804801", BUILD / "es-replication/r1/final-runs", ("rule", "cj", "rep")),
    12904901: (BUILD / "es-replication/r1/final/12904901", BUILD / "es-replication/r1/final-runs", ("rule", "cj", "rep")),
    13005001: (BUILD / "es-replication/r1/final/13005001", BUILD / "es-replication/r1/final-runs", ("rule", "cj", "rep")),
}
OUT = Path("outputs/reports/yr332_block_capacity")


def planned_curve(doc):
    """Per-block planned stock events and the resulting peaks."""
    sources = {s["container"]: s for s in doc["sources"]}
    events, start = [], collections.Counter()
    for s in doc["sources"]:
        if s["source_kind"] == "INITIAL":
            start[s["block"]] += 1
        else:
            events.append((float(s["planned_source_s"]), +1, s["block"]))
    exits = collections.Counter()
    for e in doc["schedule"]:
        if e["flow"] == "GATE_OUT":
            c = e["target"]
            events.append((float(e["gate_in_s"]) + float(e["travel_s"]), -1, sources[c]["block"]))
            exits["GATE_OUT"] += 1
    for rows in doc["vessels_by_day"].values():
        for r in rows:
            if r["work"] == "LOAD":
                for m, c in enumerate(r["targets"]):
                    events.append((float(r["start_s"]) + m * float(r["cadence_s"]), -1, sources[c]["block"]))
                    exits["LOAD"] += 1
    events.sort(key=lambda x: (x[0], -x[1]))                   # arrivals before departures at a tie
    stock, peak = dict(start), {b: (n, 0.) for b, n in start.items()}
    for t, d, b in events:
        stock[b] = stock.get(b, 0) + d
        if stock[b] > peak.get(b, (-1, 0.))[0]:
            peak[b] = (stock[b], t)
    return dict(initial=sum(start.values()), arrivals=sum(d > 0 for _, d, _ in events), exits=dict(exits),
                peak={b: dict(stock=n, day=round(t / DAY, 2)) for b, (n, t) in sorted(peak.items())})


def actual(runs, month, arm):
    path = runs / f"{month}-{arm}" / "progress.json"
    if not path.exists():
        return None
    daily = json.loads(path.read_text(encoding="utf8"))["daily"]
    peak = {}
    for r in daily:
        for b, n in r["blocks"].items():
            if n > peak.get(b, (-1, 0))[0]:
                peak[b] = (n, r["day"])
    full = sorted({b for r in daily for b, n in r["blocks"].items() if n >= CAP})
    first = min((r["day"] for r in daily if max(r["blocks"].values()) >= CAP), default=None)
    top = max(peak.items(), key=lambda kv: kv[1][0])
    return dict(full_blocks=full, first_full_day=first, top_block=top[0], top_stock=top[1][0], top_day=top[1][1],
                unfinished_last=daily[-1]["unfinished"])


def main():
    report = {}
    for month, (folder, runs, arms) in MONTHS.items():
        doc = json.load(gzip.open(folder / "month.json.gz", "rt", encoding="utf8"))
        plan = planned_curve(doc)
        top = max(plan["peak"].items(), key=lambda kv: kv[1]["stock"])
        over = {b: p for b, p in plan["peak"].items() if p["stock"] >= CAP}
        runs_out = {a: actual(runs, month, a) for a in arms}
        reached = any(r and r["full_blocks"] for r in runs_out.values())
        cause = ("input" if over else "execution delay" if reached else "no full block")
        report[str(month)] = dict(plan=dict(initial=plan["initial"], arrivals=plan["arrivals"], exits=plan["exits"],
                                            top_block=top[0], top_stock=top[1]["stock"], top_day=top[1]["day"],
                                            top_share=round(top[1]["stock"] / CAP, 3), blocks_over_capacity=over,
                                            peaks=plan["peak"]),
                                  runs=runs_out, cause=cause)
        print(month, "planned top", top[0], top[1], "| over", list(over), "| cause", cause,
              "|", {a: (r["top_block"], r["top_stock"], r["first_full_day"]) if r else None for a, r in runs_out.items()})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
