"""YR-332-ca step 1: split the saved development-test-month results by day class (no new simulation).

The classes come from the input plan, never from a policy: quiet = that day and the day before carry at most
5,000 orders; after-congestion = at most 5,000 orders after a day of 7,500 or more; congested = 7,500 or more.
Days 0 and 29 connect the month and are reported apart. Trucks are counted on their gate-entry day (gate to the
last work completion) and port calls on their start day (start to finish), as in the monthly reports.
The weighted total is truck minutes + 67 x port-call minutes. Days of one continuous month are not independent
samples, so no test is made; the reading rule is fixed in the task spec before the run.

  python scripts/v7/month_day_classes.py        writes outputs/reports/yr332_month_data_audit/day-classes/summary.json
"""
import gzip
import hashlib
import json
from math import fsum, isclose
from pathlib import Path
import subprocess

REPO = Path(__file__).resolve().parents[2]
REPORTS = REPO / "outputs/reports"
INPUT = REPORTS / "yr332_joint_turnaround/test-input.json"
OUT = REPORTS / "yr332_month_data_audit/day-classes"
DAY, VESSEL_TIME_WEIGHT = 86400, 67
QUIET_MAX, BUSY_MIN, OBSERVED_LOAD = 5000, 7500, 3500
CONNECTING = (0, 29)
CLASSES = ("quiet", "after_busy", "busy", "connecting")
RULE = "rule"
# name: (label, ledger folder, learned model, 24-minute wait promotion)
ARMS = {
    "rule": ("고전 최단 작업 우선", "yr332_unguarded_spt/evaluation", False, False),
    "rule_promoted": ("짧은 작업 우선(24분 승격)", "yr332_joint_turnaround/evaluation/SF_SPT", False, True),
    "longest_wait": ("오래 기다린 작업 우선", "yr332_joint_turnaround/evaluation/LWKR", False, True),
    "bl_previous": ("기존 모델", "yr332_joint_turnaround/evaluation/previous", True, True),
    "bl": ("bl 재학습", "yr332_joint_turnaround/evaluation/retrained", True, True),
    "bp": ("bp 30분 학습", "yr332_short_window/evaluation/retrained", True, True),
    "bt_eta": ("bt 트럭 예정 시각", "yr332_planned_times/eta/evaluation/retrained", True, True),
    "bt_etw": ("bt 본선 예정 시각", "yr332_planned_times/etw/evaluation/retrained", True, True),
    "bt_both": ("bt 둘 다", "yr332_planned_times/both/evaluation/retrained", True, True),
    "bt_both_need": ("bt 둘 다 + 필요 시각", "yr332_planned_times/both_need/evaluation/retrained", True, True),
    "bx_flat": ("bx ② 승격 없음", "yr332_gate_age_curve/flat/evaluation/retrained", True, False),
    "br_flat": ("br 1시간 승격 없음", "yr332_one_hour_flat/evaluation/retrained", True, False),
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def day_classes(days):
    loads = {d["index"]: d["load"] for d in days}
    if sorted(loads) != list(range(30)):
        raise ValueError("Expected a 30-day plan")
    out = {}
    for i, load in loads.items():
        if i in CONNECTING:
            out[i] = "connecting"
        elif load >= BUSY_MIN:
            out[i] = "busy"
        elif load <= QUIET_MAX and loads[i - 1] <= QUIET_MAX:
            out[i] = "quiet"
        elif load <= QUIET_MAX and loads[i - 1] >= BUSY_MIN:
            out[i] = "after_busy"
        else:
            raise ValueError(f"Unclassified day {i}")
    return out, loads


def ledger(folder):
    with gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8") as stream:
        trucks = {r["job"]: (r["gate"], r["finish"], r["day"]) for r in map(json.loads, stream)}
    ships = {r["ship"]: (r["start"], r["finish"]) for r in read(folder / "ships.json")}
    for start, end, *_ in (*trucks.values(), *ships.values()):
        if end is None or end < start:
            raise ValueError(f"Unfinished or reversed interval in {folder}")
    return trucks, ships


def cell():
    return dict(days=0, trucks=0, truck_s=[], ships=0, ship_s=[])


def summarize_arm(trucks, ships, classes, subset):
    cells = {c: cell() for c in (*CLASSES, "quiet_observed_load", "month")}
    per_day = {i: dict(trucks=[], ships=[]) for i in range(30)}
    for i, c in classes.items():
        cells[c]["days"] += 1
        cells["month"]["days"] += 1
        if i in subset:
            cells["quiet_observed_load"]["days"] += 1
    for gate, finish, _ in trucks.values():
        i = int(gate // DAY)
        targets = [classes[i], "month"] + (["quiet_observed_load"] if i in subset else [])
        for c in targets:
            cells[c]["truck_s"].append(finish - gate)
        per_day[i]["trucks"].append(finish - gate)
    for start, finish in ships.values():
        i = int(start // DAY)
        targets = [classes[i], "month"] + (["quiet_observed_load"] if i in subset else [])
        for c in targets:
            cells[c]["ship_s"].append(finish - start)
        per_day[i]["ships"].append(finish - start)
    out = {}
    for c, v in cells.items():
        truck_min, ship_min = fsum(v["truck_s"]) / 60, fsum(v["ship_s"]) / 60
        out[c] = dict(days=v["days"], trucks=len(v["truck_s"]), ships=len(v["ship_s"]),
                      truck_minutes=truck_min / len(v["truck_s"]) if v["truck_s"] else None,
                      ship_hours=ship_min / 60 / len(v["ship_s"]) if v["ship_s"] else None,
                      truck_total_minutes=truck_min, ship_total_minutes=ship_min,
                      weighted_total_minutes=truck_min + VESSEL_TIME_WEIGHT * ship_min)
    days = {i: dict(truck_minutes=fsum(v["trucks"]) / 60 / len(v["trucks"]) if v["trucks"] else None,
                    ships=len(v["ships"]),
                    ship_hours=fsum(v["ships"]) / 3600 / len(v["ships"]) if v["ships"] else None,
                    weighted_total_minutes=(fsum(v["trucks"]) + VESSEL_TIME_WEIGHT * fsum(v["ships"])) / 60)
            for i, v in per_day.items()}
    return out, days


def reading(model, rule):
    q, r = model["quiet"], rule["quiet"]
    truck_longer, ship_longer = q["truck_minutes"] > r["truck_minutes"], q["ship_hours"] > r["ship_hours"]
    if truck_longer and ship_longer:
        return "가: 한가한 날에도 트럭·본선 둘 다 규칙보다 길다"
    later = [model[c]["weighted_total_minutes"] > rule[c]["weighted_total_minutes"] for c in ("busy", "after_busy")]
    if not truck_longer and not ship_longer and any(later):
        return "나: 한가한 날에는 둘 다 규칙과 같거나 짧고, 혼잡한 날·혼잡 다음 날에서만 길다"
    weighted = q["weighted_total_minutes"] > r["weighted_total_minutes"]
    return "다: 트럭·본선 방향이 갈림 — 한가한 날 가중 합계 " + ("규칙보다 큼" if weighted else "규칙 이하")


def main():
    plan = read(INPUT)
    if plan["seed"] != 12204201 or plan["orders"] != 206500:
        raise ValueError("Unexpected development test month")
    classes, loads = day_classes(plan["days"])
    subset = {i for i, c in classes.items() if c == "quiet" and loads[i] == OBSERVED_LOAD}
    arms, per_day, entries, files = {}, {}, None, {}
    for name, (label, folder, learned, promoted) in ARMS.items():
        folder = REPORTS / folder
        result = read(folder / "result.json")
        window = result["windows"]["all"]
        if result["seed"] != plan["seed"] or window["unfinished_trucks"] or window["unfinished_ships"]:
            raise ValueError(f"{name} is not a complete run of the development test month")
        trucks, ships = ledger(folder)
        same = ({k: v[0] for k, v in trucks.items()}, {k: v[0] for k, v in ships.items()})
        if entries is None:
            entries = same
        elif same != entries:
            raise ValueError(f"{name} did not receive the same trucks, port calls and entry times")
        cells, days = summarize_arm(trucks, ships, classes, subset)
        month = cells["month"]
        if not isclose(month["truck_minutes"], fsum(f - g for g, f, _ in trucks.values()) / 60 / len(trucks)):
            raise ValueError("Month truck mean disagrees with the ledger")
        arms[name] = dict(label=label, learned=learned, wait_promotion=promoted, code=result["code"], **cells)
        per_day[name] = days
        files[name] = {p.name: file_sha256(p) for p in (folder / "trucks.jsonl.gz", folder / "ships.json",
                                                         folder / "result.json")}
    off_day = sum(int(g // DAY) != d for g, _, d in ledger(REPORTS / ARMS[RULE][1])[0].values())
    rule = arms[RULE]
    comparisons = {}
    for name, arm in arms.items():
        if name == RULE:
            continue
        diff = {c: dict(truck_minutes=arm[c]["truck_minutes"] - rule[c]["truck_minutes"],
                        ship_hours=arm[c]["ship_hours"] - rule[c]["ship_hours"],
                        weighted_total_minutes=arm[c]["weighted_total_minutes"] - rule[c]["weighted_total_minutes"])
                for c in (*CLASSES, "quiet_observed_load", "month")}
        excess = diff["month"]["weighted_total_minutes"]
        share = {c: diff[c]["weighted_total_minutes"] / excess for c in CLASSES} if excess else None
        quiet_days = [i for i, c in classes.items() if c == "quiet"]
        fewer = sum(per_day[name][i]["truck_minutes"] < per_day[RULE][i]["truck_minutes"] for i in quiet_days)
        comparisons[name] = dict(label=arm["label"], learned=arm["learned"], difference=diff,
                                 share_of_month_excess=share, quiet_days_truck_shorter=fewer,
                                 quiet_days=len(quiet_days),
                                 reading=reading(arm, rule) if arm["learned"] else None)
    try:
        code = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                                    capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        code, dirty = None, None
    summary = dict(task="YR-332-ca step 1", code=code, tracked_files_dirty=dirty,
                   script_sha256=file_sha256(Path(__file__)), input=INPUT.relative_to(REPO).as_posix(),
                   input_sha256=file_sha256(INPUT), seed=plan["seed"],
                   day_rule=dict(quiet_max=QUIET_MAX, busy_min=BUSY_MIN, connecting=list(CONNECTING),
                                 observed_load=OBSERVED_LOAD, vessel_time_weight=VESSEL_TIME_WEIGHT,
                                 truck_day="gate entry", ship_day="start"),
                   days={i: dict(load=loads[i], day_class=classes[i]) for i in range(30)},
                   quiet_observed_load_days=sorted(subset), trucks_off_planned_day=off_day,
                   arms=arms, comparisons=comparisons, per_day=per_day, files=files)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")
    print(path.relative_to(REPO).as_posix(), file_sha256(path))


if __name__ == "__main__":
    main()
