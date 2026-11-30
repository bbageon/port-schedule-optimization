"""Evaluate one choice per archived development decision, accounting for the size of wins and losses."""

import hashlib
import json
import math
from pathlib import Path
import random
from statistics import fmean, median, quantiles


REPORTS = Path(__file__).resolve().parents[2] / "outputs/reports"
ORIGINAL = REPORTS / "yr332_rule_headroom"
FUTURES = REPORTS / "yr332_future_resample"
WINDOW = REPORTS / "yr332_dispatch_count_horizon/summary.json"
LOADS = (3500, 7500)
WEIGHT, EPS = 67, 1e-6
SEED, DRAWS = 33227, 2000


def read(path):
    return json.loads(path.read_bytes())


def check_cost(run, baseline):
    assert (run["trucks"], run["ships"]) == (baseline["trucks"], baseline["ships"])
    assert abs(run["weighted"] - run["truck_minutes"] - WEIGHT * run["ship_minutes"]) < EPS


def decide(scores):
    best = min(scores)
    return next(i for i, score in enumerate(scores) if score - best <= EPS)


def collect():
    window = {(p["load"], p["slot"]): p for p in read(WINDOW)["points"]}
    points = []
    for load in LOADS:
        folder = ORIGINAL / str(load)
        baseline = read(folder / "runs/control.json")
        events = read(folder / "control-events.json")["events"]
        for slot, event in sorted(events.items(), key=lambda item: int(item[0])):
            slot = int(slot)
            w = window[load, slot]
            assert event["slot"] == slot and event["t"] == w["t"]
            options = ["rule"] + [f"a{i}" for i in range(len(event["alternatives"]))]
            assert len(w["final"]) == len(w["scores"]["30min"]) == len(options)
            actual = [baseline]
            for i, option in enumerate(options[1:]):
                run = read(folder / "runs" / f"s{slot:02d}-{option}.json")
                dispatch = read(WINDOW.parent / str(load) / "dispatches" / f"s{slot:02d}-{option}.json")
                # The dispatch recorder resolves the simulator instance to its terminal-wide yard block.
                assert (dispatch["decision"], dispatch["t"], dispatch["block"], dispatch["forced"]) == (
                    event["decision"],
                    event["t"],
                    w["block"],
                    run["forced"],
                )
                assert run["forced"]["job"] == event["alternatives"][i]["job"] and run["alt"] == i
                actual.append(run)
            forecasts = []
            for i, option in enumerate(options):
                check_cost(actual[i], baseline)
                assert all(
                    abs(actual[i][key] - w[ref][i]) < EPS
                    for key, ref in (
                        ("weighted", "final"),
                        ("truck_minutes", "final_truck"),
                        ("ship_minutes", "final_ship"),
                    )
                )
                values = []
                for k in (1, 2, 3):
                    run = read(FUTURES / str(load) / "runs" / f"s{slot:02d}-k{k}-{option}.json")
                    assert (run["load"], run["slot"], run["option"], run["k"]) == (load, slot, option, k)
                    assert run["same_before_horizon"]
                    check_cost(run, baseline)
                    values.append(run["weighted"])
                forecasts.append(values)
            predicted = [fmean(v) for v in forecasts]
            picks = dict(
                rule=0,
                forecast=decide(predicted),
                window=decide(w["scores"]["30min"]),
                hindsight=decide(w["final"]),
            )
            choices = {}
            for method, i in picks.items():
                chosen = actual[i]
                choices[method] = dict(
                    option=options[i],
                    truck=baseline["truck_minutes"] - chosen["truck_minutes"],
                    ship=baseline["ship_minutes"] - chosen["ship_minutes"],
                    saved=baseline["weighted"] - chosen["weighted"],
                    best=chosen["weighted"] - min(w["final"]) <= EPS,
                )
            points.append(
                dict(
                    load=load,
                    slot=slot,
                    day=1 + int(event["t"] // 86400),
                    block=w["block"],
                    options=options,
                    forecast_costs=forecasts,
                    scores_30min=w["scores"]["30min"],
                    original_costs=w["final"],
                    choices=choices,
                )
            )
    assert len(points) == 69 and sum(len(p["options"]) - 1 for p in points) == 155
    return points


def summary(points):
    methods = {}
    for method in ("rule", "forecast", "window", "hindsight"):
        rows = [p["choices"][method] for p in points]
        savings = [r["saved"] for r in rows]
        methods[method] = dict(
            best=sum(r["best"] for r in rows),
            switches=sum(r["option"] != "rule" for r in rows),
            wins=sum(v > EPS for v in savings),
            losses=sum(v < -EPS for v in savings),
            ties=sum(abs(v) <= EPS for v in savings),
            mean=fmean(savings),
            median=median(savings),
            mean_truck=fmean(r["truck"] for r in rows),
            mean_ship=fmean(r["ship"] for r in rows),
            smallest=min(savings),
            largest=max(savings),
        )
    return dict(
        n=len(points),
        methods=methods,
        forecast_over_window=methods["forecast"]["mean"] - methods["window"]["mean"],
    )


def sensitivity(points):
    groups = [[p for p in points if p["load"] == load] for load in LOADS]
    rng = random.Random(SEED)
    vs_rule, vs_window = [], []
    for _ in range(DRAWS):
        draw = [p["choices"] for group in groups for p in rng.choices(group, k=len(group))]
        vs_rule.append(fmean(c["forecast"]["saved"] for c in draw))
        vs_window.append(fmean(c["forecast"]["saved"] - c["window"]["saved"] for c in draw))

    def interval(values):
        pct = quantiles(values, n=1000, method="inclusive")
        return [pct[24], pct[974]]

    omitted = []
    for load, day in sorted({(p["load"], p["day"]) for p in points}):
        remaining = [p for p in points if (p["load"], p["day"]) != (load, day)]
        s = summary(remaining)
        omitted.append(
            dict(
                load=load,
                day=day,
                remaining=s["n"],
                vs_rule=s["methods"]["forecast"]["mean"],
                vs_window=s["forecast_over_window"],
            )
        )
    return dict(
        seed=SEED,
        draws=DRAWS,
        vs_rule=interval(vs_rule),
        vs_window=interval(vs_window),
        leave_one_load_day_out=omitted,
    )


def main():
    points = collect()
    # Reconcile the old pairwise endpoint. The new decision-level analysis also retains the five ties.
    old = read(FUTURES / "summary.json")["pairs"]
    pairs = {}
    for p in points:
        for i in range(1, len(p["options"])):
            actual = p["original_costs"][i] - p["original_costs"][0]
            if abs(actual) > EPS:
                pairs[p["load"], p["slot"], i - 1] = (
                    actual,
                    [a - b for a, b in zip(p["forecast_costs"][i], p["forecast_costs"][0])],
                )
    assert len(pairs) == len(old) == 150
    for r in old:
        actual, futures = pairs[r["load"], r["slot"], r["alt"]]
        assert len(r["futures"]) == len(futures) == 3
        assert abs(r["actual"] - actual) < EPS and all(
            abs(a - b) < EPS for a, b in zip(r["futures"], futures)
        )
    inputs = [
        FUTURES / "summary.json",
        WINDOW,
        *(ORIGINAL / str(load) / "control-events.json" for load in LOADS),
    ]
    result = dict(
        inputs={
            p.relative_to(REPORTS).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs
        },
        all=summary(points),
        by_load={load: summary([p for p in points if p["load"] == load]) for load in LOADS},
        sensitivity=sensitivity(points),
        points=points,
    )
    for group in [result["all"], *result["by_load"].values()]:
        for m in group["methods"].values():
            assert math.isclose(m["mean"], m["mean_truck"] + WEIGHT * m["mean_ship"], abs_tol=EPS)
    output = FUTURES / "choice-cost.json"
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(output)


if __name__ == "__main__":
    main()
