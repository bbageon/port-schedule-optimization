"""YR-332-d: final confirmation of the evolution-strategies policy on the three reserved months (used here only).

Months 12304301, 12404401, 12504501 (YR-332-ca step 3) are built with the generator of the development test month
(plan_month + month_crane_input.build, two independent builds must agree). Each month runs four arms to the end:
the classic shortest-job rule without the 24-minute promotion, the start network (rule imitation, before learning),
the evolution-strategies policy greedy ("highest score") and sampled ("draw"). Run with ../yr332-flat-fa00b1f9 as the
working directory.

  build <month>          the month input (two builds compared)
  run <month> <arm>      arm: rule | start | es | es-sampled
  all [--workers N]      every pending build and run, then the summary
  summarize              per-month verdicts and the final verdict (pre-registered)
"""
import argparse
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_level_search as pls  # noqa: E402  (frozen copy on sys.path, shared costs)
import torch  # noqa: E402
import month_crane_replay  # noqa: E402
from month_crane_input import build  # noqa: E402
from yard_rl.v7.crane.no_wait_promotion import NoWaitPromotionResolver  # noqa: E402
from yard_rl.v7.stage.month import DAY_S, plan_month  # noqa: E402
from yard_rl.v7.stage.seed_bundle import file_sha256  # noqa: E402

FROZEN, REPO = pls.FROZEN, pls.REPO
OUT = REPO / "outputs/reports/yr332_confirmation"
ROOT = REPO / "build/yr332_joint_turnaround/confirmation"
MONTHS = (12304301, 12404401, 12504501)
USED_MONTHS = (9400777, 12104101, 12204201)               # bh, training, development test month
ARMS = ("rule", "start", "es", "es-sampled")
MODELS = {"start": (pls.MODEL, "acf6f3088da8fa8758a81a1d4dbab732b25147c2cefbb9af054d31b3a8580a27"),
          "es": (REPO / "build/yr332_joint_turnaround/es-training/models/theta-16.pt",
                 "8d8002bde31e14eb3fac782659419bb036b4d84668bae73bc96ec65b93e20e9a")}
SAMPLE_SEED = 33211000
WINDOW = range(2, 30)                                     # measurement days 2..29 (truck gate day)
STOP_FACTOR = 3.


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def build_month(month):
    folder = ROOT / str(month)
    if (folder / "input.json").exists():
        return
    days = plan_month(month)
    own = {d.seed for d in days}
    for other in USED_MONTHS + tuple(m for m in MONTHS if m != month):
        if own & {d.seed for d in plan_month(other)}:
            raise ValueError(f"Day seeds of {month} overlap {other}")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "month.json.gz"
    with TemporaryDirectory(dir=folder) as scratch:
        a, b = (Path(scratch) / name / target.name for name in ("first", "second"))
        first, second = build(month, days, a), build(month, days, b)
        if first != second:
            raise ValueError("Independent month builds disagree")
        a.replace(target)
    first = dict(first, path=target.name)
    if file_sha256(target) != first["sha256"]:
        raise ValueError("Month file changed after building")
    save(folder / "input.json", dict(split="confirmation", seed=month, days=[d.as_dict() for d in days],
                                     orders=sum(d.load for d in days), independent_builds=2, **first))


def run_arm(month, arm):
    folder = ROOT / str(month)
    info = read(folder / "input.json")
    horizon = len(info["days"]) * DAY_S
    runs = ROOT / "runs" / f"{month}-{arm}"
    started = time.monotonic()
    if arm == "rule":
        result = month_crane_replay.run("SPT_UNGUARDED", False, info_path=folder / "input.json", manifest_dir=folder,
                                        folder=runs)
        model = None
    else:
        path, sha = MODELS["start" if arm == "start" else "es"]
        if file_sha256(path) != sha:
            raise ValueError(f"Checkpoint of {arm} changed")
        model = path
        result = month_crane_replay.run("trained", False, info_path=folder / "input.json", manifest_dir=folder,
                                        checkpoint=path, folder=runs, stochastic=(arm == "es-sampled"),
                                        sample_seed=SAMPLE_SEED, horizon=horizon,
                                        resolver_factory=NoWaitPromotionResolver, inference_device="cpu")
    with gzip.open(folder / info["path"], "rt", encoding="utf8") as stream:
        exit_travel = {e["job_id"]: float(e.get("exit_travel_s") or 0.) for e in json.load(stream)["schedule"]}
    trucks = [json.loads(x) for x in gzip.open(runs / "trucks.jsonl.gz", "rt", encoding="utf8")]
    ships = json.loads((runs / "ships.json").read_text(encoding="utf8"))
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
    save(OUT / "runs" / f"{month}-{arm}.json", dict(
        month=month, arm=arm, seconds=time.monotonic() - started, complete=bool(result["complete"]),
        unfinished_trucks=sum(r["finish"] is None for r in trucks), unfinished_ships=sum(s["finish"] is None for s in ships),
        model_sha256=None if model is None else file_sha256(model), input_sha256=info["sha256"],
        turn_minutes=math.fsum((r["seconds"] + exit_travel[r["job"]]) / 60 for r in trucks),
        **pls.costs(runs), days=dict(sorted(days.items(), key=lambda kv: int(kv[0])))))


def pool(commands, workers):
    running, failed = {}, []
    commands = list(commands)
    while commands or running:
        while commands and len(running) < workers:
            name, arguments, log_path = commands.pop(0)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log = log_path.open("w", encoding="utf8")
            running[name] = (subprocess.Popen([sys.executable, "-X", "utf8", __file__, *arguments], cwd=FROZEN,
                                              stdout=log, stderr=subprocess.STDOUT), log)
        time.sleep(10)
        for name, (proc, log) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                del running[name]
                if proc.returncode:
                    failed.append(name)
                print(time.strftime("%H:%M:%S"), f"{name} exit {proc.returncode}", flush=True)
    return failed


def run_all(workers):
    failed = pool([(f"build {m}", ["build", str(m)], ROOT / "logs" / f"build-{m}.log") for m in MONTHS
                   if not (ROOT / str(m) / "input.json").exists()], workers)
    if failed:
        raise RuntimeError(f"Builds failed: {failed}")
    failed = pool([(f"{m}/{a}", ["run", str(m), a], ROOT / "logs" / f"{m}-{a}.log") for m in MONTHS for a in ARMS
                   if not (OUT / "runs" / f"{m}-{a}.json").exists()], workers)
    print(time.strftime("%H:%M:%S"), f"runs done, failed {failed}", flush=True)
    if failed:
        raise RuntimeError(f"Runs failed: {failed}")
    summarize()


def compare(a, b):
    """Arm a against arm b: month weighted cost, window days with lower mean turn time, truck and ship averages."""
    daily = []
    for d in WINDOW:
        x, y = a["days"].get(str(d)), b["days"].get(str(d))
        if x and y and x["trucks"] and y["trucks"]:
            daily.append(x["turn_min"] / x["trucks"] - y["turn_min"] / y["trucks"])
    lower, higher = sum(v < 0 for v in daily), sum(v > 0 for v in daily)
    month = (a["weighted"] - b["weighted"]) / b["weighted"]
    need = math.ceil(2 * len(daily) / 3)
    verdict = "better" if month < 0 and lower >= need else "worse" if month > 0 and higher >= need else "similar"
    return dict(month_weighted_relative=month, window_days=len(daily), days_lower=lower, days_higher=higher,
                days_needed=need, verdict=verdict,
                turn_min_per_truck=(a["turn_minutes"] - b["turn_minutes"]) / b["trucks"],
                ship_h_per_ship=(a["ship_minutes"] - b["ship_minutes"]) / b["ships"] / 60)


def summarize():
    months = {}
    for m in MONTHS:
        arms = {a: read(OUT / "runs" / f"{m}-{a}.json") for a in ARMS}
        guards = {a: dict(complete=r["complete"], unfinished_trucks=r["unfinished_trucks"],
                          unfinished_ships=r["unfinished_ships"]) for a, r in arms.items()}
        stop = {}
        for a in ("start", "es", "es-sampled"):
            ratios = [arms[a]["days"][str(d)]["turn_min"] / arms[a]["days"][str(d)]["trucks"]
                      / (arms["rule"]["days"][str(d)]["turn_min"] / arms["rule"]["days"][str(d)]["trucks"])
                      for d in WINDOW if str(d) in arms[a]["days"] and str(d) in arms["rule"]["days"]]
            stop[a] = dict(max_ratio=max(ratios), stopped=max(ratios) > STOP_FACTOR)
        months[str(m)] = dict(
            averages={a: dict(turn_min_per_truck=r["turn_minutes"] / r["trucks"], truck_min_per_truck=r["truck_minutes"] / r["trucks"],
                              ship_h_per_ship=r["ship_minutes"] / r["ships"] / 60, weighted=r["weighted"]) for a, r in arms.items()},
            guards=guards, stop_rule=stop,
            es_vs_rule=compare(arms["es"], arms["rule"]), es_vs_start=compare(arms["es"], arms["start"]),
            start_vs_rule=compare(arms["start"], arms["rule"]), sampled_vs_rule=compare(arms["es-sampled"], arms["rule"]))
        # The judged arm must finish all work and pass the stop rule; a rule that does not finish is reported beside it.
        ok = guards["es"]["complete"] and not stop["es"]["stopped"]
        months[str(m)]["es_verdict"] = months[str(m)]["es_vs_rule"]["verdict"] if ok else "failed guard or stop rule"
        months[str(m)]["rule_finished"] = guards["rule"]["complete"]
    verdicts = [v["es_verdict"] for v in months.values()]
    final = ("confirmed" if all(v == "better" for v in verdicts)
             else "partly confirmed" if verdicts.count("better") == 2 and "worse" not in verdicts
             else "not confirmed")
    save(OUT / "summary.json", dict(months=months, verdicts=verdicts, final=final))
    for m, v in months.items():
        av = v["averages"]
        print(m, {a: f"{x['turn_min_per_truck']:.2f}m {x['ship_h_per_ship']:.2f}h" for a, x in av.items()},
              "| es vs rule", f"{100 * v['es_vs_rule']['month_weighted_relative']:+.2f}%",
              f"{v['es_vs_rule']['days_lower']}/{v['es_vs_rule']['window_days']}", v["es_verdict"])
    print("final:", final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "run", "all", "summarize"])
    parser.add_argument("month", nargs="?", type=int)
    parser.add_argument("arm", nargs="?", choices=ARMS)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.command in ("build", "run"):
        torch.set_num_threads(1)
    if args.command == "build":
        build_month(args.month)
    elif args.command == "run":
        run_arm(args.month, args.arm)
    elif args.command == "all":
        run_all(args.workers)
    else:
        summarize()
