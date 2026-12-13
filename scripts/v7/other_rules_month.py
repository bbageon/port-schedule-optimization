"""YR-332-dr (extended 2026-12-13): the six classical rules other than SPT, without the 24-minute waiting promotion,
replayed for 30 days (+ up to 5 drain days) on the development scenario 12204201 and the reserved scenarios A-C.

Same replay code, inputs and cost as the SPT arm of the confirmation (month_crane_replay.run). Only the dispatcher
changes. The promotion is switched off the way the SPT_UNGUARDED arm does it: every candidate generator is built with
mandatory_wait_frac = inf (stage/episode._rule_policy). The control arm "SPT" goes through the same switch and must
reproduce the stored SPT_UNGUARDED ledger of the development scenario exactly.

    run <scenario> <rule>      one replay (rule: FCFS_ARRIVAL NEAREST VESSEL_FCFS VESSEL_NEAREST UNIDIRECTIONAL
                               DISTANCE_WAIT, or SPT as the control on 12204201)
    all [--workers N]          every pending replay (development scenario first), then the summary
    summarize                  outputs/reports/yr332_other_rules_30day/summary.json and README.md

Run from the repository root with PYTHONPATH=src and the Windows environment ../yr331-env.
"""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import month_crane_replay  # noqa: E402
import policy_level_search as pls  # noqa: E402  (shared cost function)
import torch  # noqa: E402
from yard_rl.v7.stage import episode  # noqa: E402
from yard_rl.v7.world.integrated.candidates import CandidateGenerator  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/reports/yr332_other_rules_30day"
ROOT = REPO / "build/yr332_joint_turnaround/other-rules"
DEV = 12204201
RESERVED = (12304301, 12404401, 12504501)
RULES = ("FCFS_ARRIVAL", "NEAREST", "VESSEL_FCFS", "VESSEL_NEAREST", "UNIDIRECTIONAL", "DISTANCE_WAIT")
WEIGHT = 67
WINDOW = range(2, 30)        # judged days 3-30 (0-based keys), as in the confirmation
STOP_FACTOR = 3.
SOURCES = ("src/yard_rl/v7/stage/episode.py", "src/yard_rl/v7/world/integrated/candidates.py",
           "src/yard_rl/v7/dispatch.py", "scripts/v7/month_crane_replay.py")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inputs(scenario):
    """(input.json, manifest folder) of a scenario, exactly as its SPT arm used them."""
    if scenario == DEV:
        return REPO / "outputs/reports/yr332_joint_turnaround/test-input.json", REPO / "build/yr332_joint_turnaround"
    folder = REPO / "build/yr332_joint_turnaround/confirmation" / str(scenario)
    return folder / "input.json", folder


def spt_folder(scenario):
    """Stored SPT_UNGUARDED ledgers (trucks.jsonl.gz, ships.json) of a scenario."""
    if scenario == DEV:
        return REPO / "outputs/reports/yr332_unguarded_spt/evaluation"
    return REPO / "build/yr332_joint_turnaround/confirmation/runs" / f"{scenario}-rule"


class NoPromotionCandidateGenerator(CandidateGenerator):
    """Candidate generator with the waiting promotion off, as in the SPT_UNGUARDED arm."""

    def __init__(self, *args, **kwargs):
        kwargs["mandatory_wait_frac"] = float("inf")
        super().__init__(*args, **kwargs)


def ledger_days(info_path, manifest_dir, folder):
    """Per gate-entry day: trucks, truck minutes (to the last yard job), turn minutes (to the exit), ships, ship minutes."""
    info = read(info_path)
    with gzip.open(Path(manifest_dir) / info["path"], "rt", encoding="utf8") as stream:
        exit_travel = {e["job_id"]: float(e.get("exit_travel_s") or 0.) for e in json.load(stream)["schedule"]}
    trucks = [json.loads(x) for x in gzip.open(Path(folder) / "trucks.jsonl.gz", "rt", encoding="utf8")]
    ships = json.loads((Path(folder) / "ships.json").read_text(encoding="utf8"))
    days = {}
    for r in trucks:
        d = days.setdefault(str(r["day"]), dict(trucks=0, truck_min=0., turn_min=0., ships=0, ship_min=0.))
        d["trucks"] += 1
        d["truck_min"] += r["seconds"] / 60
        d["turn_min"] += (r["seconds"] + exit_travel[r["job"]]) / 60
    for s in ships:
        d = days.setdefault(str(s["day"]), dict(trucks=0, truck_min=0., turn_min=0., ships=0, ship_min=0.))
        d["ships"] += 1
        d["ship_min"] += s["seconds"] / 60
    return dict(unfinished_trucks=sum(r["finish"] is None for r in trucks),
                unfinished_ships=sum(s["finish"] is None for s in ships),
                turn_minutes=math.fsum((r["seconds"] + exit_travel[r["job"]]) / 60 for r in trucks),
                **pls.costs(Path(folder)), days=dict(sorted(days.items(), key=lambda kv: int(kv[0]))))


def run_rule(scenario, rule):
    if rule not in RULES and not (rule == "SPT" and scenario == DEV):
        raise ValueError(f"{rule} on {scenario} is not registered")
    info_path, manifest_dir = inputs(scenario)
    folder = ROOT / f"{scenario}-{rule}"
    started = time.monotonic()
    torch.set_num_threads(1)
    episode.CandidateGenerator = NoPromotionCandidateGenerator      # promotion off for this process only
    result = month_crane_replay.run(rule, False, info_path=info_path, manifest_dir=manifest_dir, folder=folder)
    code = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=REPO).strip()
    save(OUT / "runs" / f"{scenario}-{rule}.json", dict(
        scenario=scenario, rule=rule, promotion=False, seconds=time.monotonic() - started,
        complete=bool(result["complete"]), input_sha256=read(info_path)["sha256"], code=code,
        sources={p: sha(REPO / p) for p in SOURCES}, **ledger_days(info_path, manifest_dir, folder)))


def pool(commands, workers):
    running, failed = {}, []
    commands = list(commands)
    while commands or running:
        while commands and len(running) < workers:
            name, arguments, log_path = commands.pop(0)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log = log_path.open("w", encoding="utf8")
            running[name] = (subprocess.Popen([sys.executable, "-X", "utf8", "-u", __file__, *arguments], cwd=REPO,
                                              stdout=log, stderr=subprocess.STDOUT), log)
            print(time.strftime("%H:%M:%S"), f"{name} started", flush=True)
        time.sleep(20)
        for name, (proc, log) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                del running[name]
                if proc.returncode:
                    failed.append(name)
                print(time.strftime("%H:%M:%S"), f"{name} exit {proc.returncode}", flush=True)
    return failed


def run_all(workers):
    jobs = [(DEV, "SPT")] + [(DEV, r) for r in RULES] + [(m, r) for m in RESERVED for r in RULES]
    commands = [(f"{s}/{r}", ["run", str(s), r], ROOT / "logs" / f"{s}-{r}.log") for s, r in jobs
                if not (OUT / "runs" / f"{s}-{r}.json").exists()]
    print(time.strftime("%H:%M:%S"), f"{len(commands)} runs pending, {workers} at a time", flush=True)
    failed = pool(commands, workers)
    print(time.strftime("%H:%M:%S"), f"runs done, failed {failed}", flush=True)
    summarize()


def weighted(x):
    return x["truck_minutes"] + WEIGHT * x["ship_minutes"]


def by_load(arm, rule_days, info_path):
    """Judged-window sums by daily truck demand: truck minutes, ship minutes, weighted cost, against SPT."""
    loads = {str(k): d["load"] for k, d in enumerate(read(info_path)["days"])}
    out = {}
    for k in WINDOW:
        a, b = arm["days"].get(str(k)), rule_days.get(str(k))
        if not a or not b:
            continue
        g = out.setdefault(str(loads[str(k)]), dict(days=0, trucks=0, ships=0, truck_min=0., ship_min=0.,
                                                       spt_truck_min=0., spt_ship_min=0.))
        g["days"] += 1
        g["trucks"] += a["trucks"]
        g["ships"] += a["ships"]
        g["truck_min"] += a["truck_min"]
        g["ship_min"] += a["ship_min"]
        g["spt_truck_min"] += b["truck_min"]
        g["spt_ship_min"] += b["ship_min"]
    for g in out.values():
        g["truck_min_per_visit_minus_spt"] = (g["truck_min"] - g["spt_truck_min"]) / g["trucks"]
        g["ship_h_per_call_minus_spt"] = (g["ship_min"] - g["spt_ship_min"]) / g["ships"] / 60 if g["ships"] else None
        g["cost_vs_spt"] = ((g["truck_min"] + WEIGHT * g["ship_min"]) / (g["spt_truck_min"] + WEIGHT * g["spt_ship_min"])
                            - 1)
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def compare(arm, spt):
    daily = []
    ratios = []
    for k in WINDOW:
        a, b = arm["days"].get(str(k)), spt["days"].get(str(k))
        if a and b and a["trucks"] and b["trucks"]:
            daily.append(a["turn_min"] / a["trucks"] - b["turn_min"] / b["trucks"])
            ratios.append((k, (a["turn_min"] / a["trucks"]) / (b["turn_min"] / b["trucks"])))
    over = [k for k, r in ratios if r > STOP_FACTOR]
    return dict(cost_vs_spt=weighted(arm) / weighted(spt) - 1,
                truck_min_per_visit=arm["truck_minutes"] / arm["trucks"], ship_h_per_call=arm["ship_minutes"] / arm["ships"] / 60,
                truck_min_per_visit_minus_spt=arm["truck_minutes"] / arm["trucks"] - spt["truck_minutes"] / spt["trucks"],
                ship_h_per_call_minus_spt=(arm["ship_minutes"] / arm["ships"] - spt["ship_minutes"] / spt["ships"]) / 60,
                days_lower=sum(v < 0 for v in daily), window_days=len(daily),
                max_daily_ratio=max((r for _, r in ratios), default=None),
                stop_condition_first_key=over[0] if over else None)


def summarize():
    out = dict(definition=dict(
        question="Is there a rule with lower 30-day weighted cost than SPT under the test conditions (A-C)? "
                 "Development scenario: descriptive ranking and differences by daily demand.",
        promotion="off for every arm (mandatory_wait_frac = inf)", weight=WEIGHT, window="keys 2-29 (days 3-30)",
        stop_condition=f"daily mean truck turn time above {STOP_FACTOR:g} x SPT, recorded with its first day"),
        scenarios={})
    for scenario in (DEV, *RESERVED):
        info_path, manifest_dir = inputs(scenario)
        spt_path = (OUT / "runs" / f"{DEV}-SPT-stored.json") if scenario == DEV else None
        if scenario == DEV:
            if not spt_path.exists():
                save(spt_path, dict(scenario=DEV, rule="SPT_UNGUARDED (stored)",
                                    **ledger_days(info_path, manifest_dir, spt_folder(DEV))))
            spt = read(spt_path)
        else:
            spt = read(REPO / "outputs/reports/yr332_confirmation/runs" / f"{scenario}-rule.json")
        rows = {}
        for rule in RULES + (("SPT",) if scenario == DEV else ()):
            path = OUT / "runs" / f"{scenario}-{rule}.json"
            if not path.exists():
                rows[rule] = None
                continue
            arm = read(path)
            row = dict(complete=arm["complete"], unfinished_trucks=arm["unfinished_trucks"],
                       unfinished_ships=arm["unfinished_ships"], **compare(arm, spt),
                       by_load=by_load(arm, spt["days"], info_path) if scenario == DEV else None)
            rows[rule] = row
        entry = dict(spt=dict(truck_min_per_visit=spt["truck_minutes"] / spt["trucks"],
                              ship_h_per_call=spt["ship_minutes"] / spt["ships"] / 60, weighted=weighted(spt)),
                     rules=rows)
        done = {r: v for r, v in rows.items() if v and r != "SPT"}
        if scenario == DEV and rows.get("SPT"):
            arm = read(OUT / "runs" / f"{DEV}-SPT.json")
            entry["control_reproduces_stored_spt"] = (abs(arm["truck_minutes"] - spt["truck_minutes"]) < 1e-6
                                                      and abs(arm["ship_minutes"] - spt["ship_minutes"]) < 1e-6)
        if scenario != DEV:
            es = read(REPO / "outputs/reports/yr332_confirmation/runs" / f"{scenario}-es.json")
            entry["trained_vs_spt"] = weighted(es) / weighted(spt) - 1
            lower = {r: v["cost_vs_spt"] for r, v in done.items() if v["complete"] and v["cost_vs_spt"] < 0}
            entry["rules_below_spt"] = lower
            if done:
                best = min(done, key=lambda r: done[r]["cost_vs_spt"])
                arm = read(OUT / "runs" / f"{scenario}-{best}.json")
                entry["best_other_rule"] = dict(rule=best, cost_vs_spt=done[best]["cost_vs_spt"],
                                                trained_vs_best=weighted(es) / weighted(arm) - 1)
        out["scenarios"][str(scenario)] = entry
    save(OUT / "summary.json", out)
    print(json.dumps({s: {r: (None if v is None else round(100 * v["cost_vs_spt"], 2)) for r, v in e["rules"].items()}
                      for s, e in out["scenarios"].items()}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "all", "summarize"))
    parser.add_argument("scenario", nargs="?", type=int)
    parser.add_argument("rule", nargs="?")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.action == "run":
        run_rule(args.scenario, args.rule)
    elif args.action == "all":
        run_all(args.workers)
    else:
        summarize()
