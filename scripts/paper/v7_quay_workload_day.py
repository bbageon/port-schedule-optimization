"""Which scenario day does figure 2(b) of the v7 manuscript show? (YR-332-cq item 76, 2026-12-15)

Figure 2(b) (docs/paper/v7/english/figures/quay-workload.tex) draws hourly scheduled discharge and
loading moves as hard-coded plot coordinates. This script recounts the hourly moves of every day of a
stored 30-day scenario and reports the day whose counts match the figure.

Input (stored, untracked): build/yr332_joint_turnaround/confirmation/<seed>/input.json and the
month file it points to. Output: docs/paper/v7/quay-workload-day.json

    python scripts/paper/v7_quay_workload_day.py            # scenario A (seed 12304301)
"""
from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path

FIGURE = Path("docs/paper/v7/english/figures/quay-workload.tex")
ROOT = Path("build/yr332_joint_turnaround/confirmation")
OUT = Path("docs/paper/v7/quay-workload-day.json")


def figure_series() -> tuple[list[int], list[int]]:
    """Hourly discharge (dashed line) and loading (solid line) counts drawn in the figure."""
    text = FIGURE.read_text(encoding="utf8")
    lines = re.findall(r"\\draw\[(land|quay)[^\]]*\] plot coordinates \{([^}]*)\}", text)
    series = {k: [int(float(y)) for _, y in re.findall(r"\(([\d.]+),([\d.]+)\)", c)] for k, c in lines}
    return series["land"], series["quay"]


def hourly(vessels: list[dict], day: int) -> tuple[list[int], list[int], int]:
    discharge, loading, spill = [0] * 24, [0] * 24, 0
    for st in vessels:
        for k in range(int(st["moves"])):
            hour = int((st["start_s"] + k * st["cadence_s"] - day * 86400) // 3600)
            if 0 <= hour < 24:
                (discharge if st["work"] == "DISCHARGE" else loading)[hour] += 1
            else:
                spill += 1
    return discharge, loading, spill


def main(seed: int = 12304301) -> None:
    fig_d, fig_l = figure_series()
    folder = ROOT / str(seed)
    info = json.loads((folder / "input.json").read_text(encoding="utf8"))
    with gzip.open(folder / info["path"], "rt", encoding="utf8") as stream:
        data = json.load(stream)
    rows = []
    for day in sorted(int(k) for k in data["vessels_by_day"]):
        d, l, spill = hourly(data["vessels_by_day"][str(day)], day)
        error = sum(abs(a - b) for a, b in zip(d, fig_d)) + sum(abs(a - b) for a, b in zip(l, fig_l))
        rows.append({"day_index": day, "day_1_based": day + 1, "abs_error": error,
                     "discharge": sum(d), "loading": sum(l), "moves_outside_day": spill})
    rows.sort(key=lambda r: (r["abs_error"], r["day_index"]))
    result = {"figure": FIGURE.as_posix(), "seed": seed, "scenario": "A" if seed == 12304301 else None,
              "figure_discharge": sum(fig_d), "figure_loading": sum(fig_l),
              "best_match": rows[0], "next_best": rows[1:3]}
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12304301)
