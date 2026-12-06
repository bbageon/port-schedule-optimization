"""YR-332-cr: replicate YR-332-cj (evolution strategies on the weighted cost) with new noise directions and new inputs.

Everything is es_training.py's (rule-imitation start, three-day inputs of 7,500 trucks a day, 16 pairs, sigma 0.032,
Adam 0.01, 16 generations, weighted-cost ranks, two validation inputs) except the noise seed and the input seeds. The
replicate's final policy is then replayed on the development month and on the three reserved months that YR-332-cn
and YR-332-cp never used (12804801, 12904901, 13005001), beside the classic rule and YR-332-cj's policy. Month verdicts
follow YR-332-d. Run with the frozen copy ../yr332-flat-fa00b1f9 as the working directory.

  seeds | inputs | train | test | final | all [--workers N] | summarize
  build <seed> | run <seed> <policy> | final-build <month> | final-run <month> <arm>     single jobs of the pool
"""
import argparse
import math
from pathlib import Path
import random
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import es_training as est  # noqa: E402  (frozen copy first on sys.path)
import joint_es_training as jes  # noqa: E402  (replay with stop guard, month ledgers)
import confirmation_judgment as cfj  # noqa: E402  (YR-332-d month verdicts)
import torch  # noqa: E402

REPLICATE = "r1"
CJ_OUT, CJ_ROOT = est.OUT, est.ROOT
CJ_MODEL, CJ_SHA = est.checkpoint_path(est.GENERATIONS), "8d8002bde31e14eb3fac782659419bb036b4d84668bae73bc96ec65b93e20e9a"
REPO, FROZEN = est.REPO, est.FROZEN
OUT = REPO / "outputs/reports/yr332_es_replication" / REPLICATE
ROOT = REPO / "build/yr332_joint_turnaround/es-replication" / REPLICATE
NOISE_SEED, SHUFFLE_SEED, CANDIDATES = 33215000, 33215100, 80
MONTHS = (12804801, 12904901, 13005001)
ARMS = ("rule", "cj", "rep")
BAND = (9_900_000, 9_996_999)
SCAN_ROOTS = ("src", "scripts", ".claude", "docs", "outputs", "build")
SUFFIXES = {".json", ".jsonl", ".py", ".md", ".csv", ".yaml", ".yml", ".txt", ".log"}
NUMBER = re.compile(rb"(?<![0-9])(?<![0-9]\.)[0-9]{7,9}(?![0-9])(?!\.[0-9])")
save, read, note = est.save, est.read, est.note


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
        time.sleep(5)
        for name, (proc, log) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                del running[name]
                if proc.returncode:
                    failed.append(name)
                note(f"{name} exit {proc.returncode}")
    return failed


# es_training's functions read these module globals at call time.
est.OUT, est.ROOT, est.NOISE_SEED, est.pool = OUT, ROOT, NOISE_SEED, pool


def seeds():
    if (OUT / "seeds.json").exists():
        return
    own = Path(__file__).resolve()
    found, files = set(), 0
    paths = [p for root in SCAN_ROOTS for p in (REPO / root).rglob("*") if p.suffix in SUFFIXES]
    for p in paths + list(REPO.glob("*.md")):
        if not p.is_file() or p.resolve() == own or OUT in p.parents or ROOT in p.parents:
            continue
        found |= {v for v in map(int, NUMBER.findall(p.read_bytes())) if BAND[0] <= v <= BAND[1] + 3000}
        files += 1
    order = list(range(BAND[0], BAND[1] + 1))
    random.Random(SHUFFLE_SEED).shuffle(order)
    kept, taken = [], set()
    for s in order:
        days = {s + 1000 * k for k in range(4)}
        if not days & found and not days & taken:
            kept.append(s)
            taken |= days
        if len(kept) == CANDIDATES:
            break
    save(OUT / "seeds.json", dict(
        rule=(f"random.Random({SHUFFLE_SEED}) shuffle of {BAND[0]}..{BAND[1]}; keep a seed when it and its three day seeds "
              f"appear in none of the scanned files and avoid the seeds kept before; first {CANDIDATES}"),
        candidates=kept, noise_seed=NOISE_SEED, scanned_files=files, band_values_found=len(found),
        code=subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip(),
        script_sha256=est.file_sha256(Path(__file__))))
    note(f"seeds: {len(kept)} candidates")


# ---------------------------------------------------------------- development month and reserved months
def test_dev():
    est.test_month("es")                               # writes OUT/evaluation/es.json for the replicate's generation 16


def final_build(month):
    folder = ROOT / "final" / str(month)
    if (folder / "input.json").exists():
        return
    days = jes.plan_month(month)
    own = {d.seed for d in days}
    for other in list(jes.USED_MONTHS.values()) + [m for m in MONTHS if m != month]:
        if own & {d.seed for d in jes.plan_month(other)}:
            raise ValueError(f"Day seeds of {month} overlap {other}")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "month.json.gz"
    with TemporaryDirectory(dir=folder) as scratch:
        a, b = (Path(scratch) / name / target.name for name in ("first", "second"))
        first, second = jes.build(month, days, a), jes.build(month, days, b)
        if first != second:
            raise ValueError("Independent month builds disagree")
        a.replace(target)
    first = dict(first, path=target.name)
    if est.file_sha256(target) != first["sha256"]:
        raise ValueError("Month file changed after building")
    save(folder / "input.json", dict(split="replication", seed=month, days=[d.as_dict() for d in days],
                                     orders=sum(d.load for d in days), independent_builds=2, **first))


def final_run(month, arm):
    folder = ROOT / "final" / str(month)
    info = read(folder / "input.json")
    travel = jes.exit_travel(folder / info["path"])
    runs = ROOT / "final-runs" / f"{month}-{arm}"
    model = None if arm == "rule" else CJ_MODEL if arm == "cj" else est.checkpoint_path(est.GENERATIONS)
    if arm == "cj" and est.file_sha256(model) != CJ_SHA:
        raise ValueError("The YR-332-cj policy changed")
    started = time.monotonic()
    if arm == "rule":
        result, stopped = jes.replay(None, "SPT_UNGUARDED", info_path=folder / "input.json", manifest_dir=folder, folder=runs)
    else:
        result, stopped = jes.replay(jes.rule_limit(ROOT / "final-runs" / f"{month}-rule" / "progress.json"), "trained",
                                     info_path=folder / "input.json", manifest_dir=folder, checkpoint=model, folder=runs,
                                     stochastic=False, horizon=len(info["days"]) * jes.DAY_S,
                                     resolver_factory=jes.NoWaitPromotionResolver, inference_device="cpu")
    record = dict(month=month, arm=arm, seconds=time.monotonic() - started, input_sha256=info["sha256"],
                  model_sha256=None if model is None else est.file_sha256(model), stopped=stopped or None,
                  complete=bool(result and result["complete"]), loads=[d["load"] for d in info["days"]])
    if not stopped:
        record.update(jes.ledger(runs, travel))
    save(OUT / "final" / f"{month}-{arm}.json", record)


def final(workers):
    stages = [[(f"build {m}", ["final-build", str(m)], ROOT / "logs" / f"final-build-{m}.log", ROOT / "final" / str(m) / "input.json")
               for m in MONTHS],
              [(f"{m}/rule", ["final-run", str(m), "rule"], ROOT / "logs" / f"final-{m}-rule.log", OUT / "final" / f"{m}-rule.json")
               for m in MONTHS],
              [(f"{m}/{a}", ["final-run", str(m), a], ROOT / "logs" / f"final-{m}-{a}.log", OUT / "final" / f"{m}-{a}.json")
               for m in MONTHS for a in ("cj", "rep")]]
    for stage in stages:
        failed = pool([c[:3] for c in stage if not c[3].exists()], workers)
        if failed:
            raise RuntimeError(f"Final runs failed: {failed}")


def verdict(a, b):
    """YR-332-d month verdict of arm a against the rule b, after its guards (finished, never stopped, daily ratio <= 3)."""
    if a.get("stopped") or not a["complete"]:
        return dict(verdict="failed guard")
    ratios = [(a["days"][str(d)]["turn_min"] / a["days"][str(d)]["trucks"]) / (b["days"][str(d)]["turn_min"] / b["days"][str(d)]["trucks"])
              for d in cfj.WINDOW if str(d) in a["days"] and str(d) in b["days"]]
    out = cfj.compare(a, b)
    if max(ratios) > cfj.STOP_FACTOR:
        out["verdict"] = "failed guard"
    out["max_daily_ratio"] = max(ratios)
    return out


def summarize():
    report = {}
    if (OUT / "inputs.json").exists():
        plan = read(OUT / "inputs.json")
        report["generations"] = [{k: v for k, v in read(p).items() if k != "inputs"} for p in sorted((OUT / "generations").glob("g*.json"))]
        report["validation"] = {}
        for g in est.VALIDATE_AT:
            rows = [OUT / "runs" / f"{s}-final-{g:02d}.json" for s in plan["validation"]]
            if all(r.exists() for r in rows):
                policy = sum(read(r)["weighted"] for r in rows)
                rule = sum(read(OUT / "runs" / f"{s}-rule.json")["weighted"] for s in plan["validation"])
                report["validation"][str(g)] = dict(policy=policy, rule=rule, vs_rule=(policy - rule) / rule)
    if (OUT / "evaluation" / "es.json").exists():
        rep, rule, cj = (read(p) for p in (OUT / "evaluation" / "es.json", CJ_OUT / "evaluation" / "rule.json", CJ_OUT / "evaluation" / "es.json"))
        report["development_month"] = {n: dict(truck_min_per_truck=r["truck_minutes"] / r["trucks"], ship_h_per_ship=r["ship_minutes"] / r["ships"] / 60,
                                               vs_rule=(r["weighted"] - rule["weighted"]) / rule["weighted"]) for n, r in (("rule", rule), ("cj", cj), ("rep", rep))}
    paths = {(m, a): OUT / "final" / f"{m}-{a}.json" for m in MONTHS for a in ARMS}
    if all(p.exists() for p in paths.values()):
        months = {}
        for m in MONTHS:
            arms = {a: read(paths[(m, a)]) for a in ARMS}
            months[str(m)] = dict(rep_vs_rule=verdict(arms["rep"], arms["rule"]), cj_vs_rule=verdict(arms["cj"], arms["rule"]),
                                  rep_vs_cj=cfj.compare(arms["rep"], arms["cj"]) if not (arms["rep"].get("stopped") or arms["cj"].get("stopped")) else None,
                                  averages={a: {k: r.get(k) for k in ("turn_min_per_truck", "ship_h_per_ship", "weighted", "complete", "stopped")}
                                            for a, r in arms.items()})
        verdicts = [v["rep_vs_rule"]["verdict"] for v in months.values()]
        report["reserved_months"] = dict(months=months, verdicts=verdicts, final=(
            "replicated" if verdicts.count("better") == 3 else
            "partly replicated" if verdicts.count("better") == 2 and not {"worse", "failed guard"} & set(verdicts) else "not replicated"))
    save(OUT / "summary.json", report)
    for g, v in report.get("validation", {}).items():
        print(f"validation {g}: {100 * v['vs_rule']:+.2f}%")
    if "development_month" in report:
        print("development month:", {k: f"{100 * v['vs_rule']:+.2f}%" for k, v in report["development_month"].items()})
    if "reserved_months" in report:
        print("reserved months:", report["reserved_months"]["verdicts"], report["reserved_months"]["final"])


def reference():
    """Report-only comparisons, never a verdict: every pair on every reserved month whatever the guards say,
    and who left work unfinished. Added after the run (12/07) to explain guard failures; summary.json is unchanged."""
    out = {}
    for m in MONTHS:
        arms = {a: read(OUT / "final" / f"{m}-{a}.json") for a in ARMS}
        row = dict(unfinished={a: dict(trucks=r.get("unfinished_trucks"), ships=r.get("unfinished_ships"),
                                       complete=r["complete"]) for a, r in arms.items()})
        for a, b in (("rep", "rule"), ("cj", "rule"), ("rep", "cj")):
            x, y = arms[a], arms[b]
            ratios = [(x["days"][str(d)]["turn_min"] / x["days"][str(d)]["trucks"])
                      / (y["days"][str(d)]["turn_min"] / y["days"][str(d)]["trucks"])
                      for d in cfj.WINDOW if str(d) in x["days"] and str(d) in y["days"]]
            row[f"{a}_vs_{b}"] = dict(**cfj.compare(x, y), max_daily_ratio=max(ratios))
        out[str(m)] = row
    save(OUT / "reference.json", out)
    for m, row in out.items():
        print(m, {k: (f"{100 * v['month_weighted_relative']:+.2f}%", v["days_lower"], v["verdict"])
                  for k, v in row.items() if k != "unfinished"})


def run_all(workers):
    seeds()
    est.inputs(workers)
    est.train(workers)
    if not (OUT / "evaluation" / "es.json").exists():
        if pool([("test", ["test"], ROOT / "logs" / "test.log")], 1):
            raise RuntimeError("Development month run failed")
    final(workers)
    summarize()
    note("all done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["seeds", "inputs", "build", "run", "train", "test", "final", "final-build",
                                            "final-run", "all", "summarize", "reference"])
    parser.add_argument("a", nargs="?")
    parser.add_argument("b", nargs="?")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.command in ("build", "run", "test", "final-build", "final-run"):
        torch.set_num_threads(1)
    if args.command == "seeds":
        seeds()
    elif args.command == "inputs":
        est.inputs(args.workers)
    elif args.command == "build":
        est.build_input(int(args.a))
    elif args.command == "run":
        est.run_policy(int(args.a), args.b)
    elif args.command == "train":
        est.train(args.workers)
    elif args.command == "test":
        test_dev()
    elif args.command == "final":
        final(args.workers)
    elif args.command == "final-build":
        final_build(int(args.a))
    elif args.command == "final-run":
        final_run(int(args.a), args.b)
    elif args.command == "all":
        run_all(args.workers)
    elif args.command == "reference":
        reference()
    else:
        summarize()
