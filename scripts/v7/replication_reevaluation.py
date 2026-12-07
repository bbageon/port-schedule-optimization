"""YR-332-cw: re-evaluate the cr replicate (r1 generation 16) beside YR-332-cj and the classic rule on new reserved
months that pass the input-only feasibility check. No training. Run with the frozen copy ../yr332-flat-fa00b1f9 as
the working directory (PYTHONPATH=src), like YR-332-cr.

Protocol (pre-registered in the cw spec; user approval 2026-12-07 "예정사항 진행하면 될 것 같아"):
  months   CANDIDATES in order; keep a month when it and its 30 day seeds appear in no scanned repository file, share
           no day seed with used months, build identically twice and pass month_feasibility.check (every block's
           planned peak <= 90% of 1,440 slots). The first three are judged, the next two are spares.
  runs     rule, cj, rep on each month, rule first (the policies' midnight stop limit reads the rule's backlog);
           same settings as cr: greedy, no-wait promotion resolver, CPU, 30 days + 5 drain days.
  metric   ledgers with every truck time capped at 24 h and every ship time at 72 h (restricted means); the cut-at-end
           values are kept beside them as lower bounds; unfinished counts are reported apart.
  guard    symmetric: the judged arm fails when it was stopped, left more unfinished trucks or ships than the rule, or
           had a window day above 3x the rule's mean turn time. A month where all three arms left work is invalid and
           is replaced by the next spare.
  verdict  YR-332-d month rule on the capped ledgers; final as cr: replicated / partly replicated / not replicated.

  months [--workers N] | runs [--workers N] | all [--workers N] | summarize
  build <month> | run <month> <arm>          single jobs of the pool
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
import es_replication as er  # noqa: E402  (r1 paths and models; patches es_training globals to r1)
import joint_es_training as jes  # noqa: E402
import confirmation_judgment as cfj  # noqa: E402
import month_feasibility as mf  # noqa: E402
import torch  # noqa: E402
from yard_rl.v7.stage.initial_stock import InitialStockError  # noqa: E402  (frozen copy on PYTHONPATH)

est = er.est
REPO, FROZEN = er.REPO, er.FROZEN
OUT = REPO / "outputs/reports/yr332_replication_reevaluation"
ROOT = REPO / "build/yr332_joint_turnaround/replication-reevaluation"
# 1{20+k}0{40+k}01 for k = 13..29, the next numbers after earlier candidate lists. The first seven were the
# pre-registered list; four of them could not be built (InitialStockError), so before any run the list was
# extended with the next ten numbers of the same rule and unbuildable months are skipped (12/07 amendment).
CANDIDATES = tuple(int(f"1{20 + k}0{40 + k}01") for k in range(13, 30))
NEEDED, SPARES = 3, 2
USED = dict(jes.USED_MONTHS, **{"cr reserved 1": 12804801, "cr reserved 2": 12904901, "cr reserved 3": 13005001})
ARMS = ("rule", "cj", "rep")
REP_MODEL = est.checkpoint_path(est.GENERATIONS)
TAU_TRUCK_S, TAU_SHIP_S = 24 * 3600., 72 * 3600.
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


def scan(wanted):
    own, found, files = Path(__file__).resolve(), set(), 0
    paths = [p for root in er.SCAN_ROOTS for p in (REPO / root).rglob("*") if p.suffix in er.SUFFIXES]
    for p in paths + list(REPO.glob("*.md")):
        if not p.is_file() or p.resolve() == own or OUT in p.parents or ROOT in p.parents:
            continue
        found |= {v for v in map(int, er.NUMBER.findall(p.read_bytes())) if v in wanted}
        files += 1
    return found, files


# ---------------------------------------------------------------- months
def build(month):
    folder = ROOT / "months" / str(month)
    if (folder / "input.json").exists() or (folder / "unbuildable.json").exists():
        return
    days = jes.plan_month(month)
    own = {d.seed for d in days}
    for other in list(USED.values()) + [m for m in CANDIDATES if m != month]:
        if own & {d.seed for d in jes.plan_month(other)}:
            raise ValueError(f"Day seeds of {month} overlap {other}")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "month.json.gz"
    with TemporaryDirectory(dir=folder) as scratch:
        a, b = (Path(scratch) / name / target.name for name in ("first", "second"))
        try:
            first, second = jes.build(month, days, a), jes.build(month, days, b)
        except InitialStockError as error:          # the generator cannot place the initial stock: skip the month
            save(folder / "unbuildable.json", dict(month=month, error=repr(error)))
            return
        if first != second:
            raise ValueError("Independent month builds disagree")
        a.replace(target)
    first = dict(first, path=target.name)
    if est.file_sha256(target) != first["sha256"]:
        raise ValueError("Month file changed after building")
    save(folder / "input.json", dict(split="replication re-evaluation", seed=month, days=[d.as_dict() for d in days],
                                     orders=sum(d.load for d in days), independent_builds=2, **first))


def months(workers):
    if (OUT / "months.json").exists():
        return
    day_sets = {c: {c, *(d.seed for d in jes.plan_month(c))} for c in CANDIDATES}
    found, files = scan(set().union(*day_sets.values()))
    used = {s for m in USED.values() for s in (m, *(d.seed for d in jes.plan_month(m)))}
    rows, eligible = [], []
    for c in CANDIDATES:
        row = dict(seed=c, overlaps_used_months=sorted(day_sets[c] & used), found_in_files=sorted(day_sets[c] & found))
        if not row["overlaps_used_months"] and not row["found_in_files"]:
            eligible.append(c)
        rows.append(row)
    failed = pool([(f"build {c}", ["build", str(c)], ROOT / "logs" / f"build-{c}.log") for c in eligible], workers)
    if failed:
        raise RuntimeError(f"Month builds failed: {failed}")
    passing = []
    for row in rows:
        if row["seed"] not in eligible:
            row["status"] = "excluded before build"
            continue
        if (ROOT / "months" / str(row["seed"]) / "unbuildable.json").exists():
            row["status"] = "excluded: unbuildable (InitialStockError)"
            continue
        doc = json.load(gzip.open(ROOT / "months" / str(row["seed"]) / "month.json.gz", "rt", encoding="utf8"))
        row["capacity"] = mf.check(doc)
        row["status"] = "feasible" if row["capacity"]["ok"] else "infeasible (block capacity)"
        if row["capacity"]["ok"]:
            passing.append(row["seed"])
    judged, spares = passing[:NEEDED], passing[NEEDED:NEEDED + SPARES]
    if len(judged) < NEEDED:
        raise ValueError(f"Only {len(judged)} feasible months")
    for row in rows:
        row["role"] = "judged" if row["seed"] in judged else "spare" if row["seed"] in spares else None
    save(OUT / "months.json", dict(
        rule=("candidates in order; keep when the month and its 30 day seeds are in no scanned file, share no day seed "
              "with used months, can be built (unbuildable ones skipped), build identically twice and pass month_feasibility.check (planned block peak <= "
              f"{mf.SHARE:.0%} of 1,440); first {NEEDED} judged, next {SPARES} spares"),
        candidates=rows, judged=judged, spares=spares, used_months=USED, scanned_files=files,
        rep_model_sha256=est.file_sha256(REP_MODEL), cj_model_sha256=er.CJ_SHA,
        code=subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip(),
        frozen=subprocess.run(["git", "rev-parse", "HEAD"], cwd=FROZEN, capture_output=True, text=True).stdout.strip(),
        script_sha256=est.file_sha256(Path(__file__))))
    note(f"months: judged {judged}, spares {spares}")


# ---------------------------------------------------------------- runs
def capped_ledger(folder, travel):
    """jes.ledger with every truck time capped at 24 h and every ship time at 72 h (restricted means)."""
    trucks = [json.loads(x) for x in gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8")]
    ships = json.loads((folder / "ships.json").read_text(encoding="utf8"))
    days = {}
    for r in trucks:
        s = min(r["seconds"], TAU_TRUCK_S)
        d = days.setdefault(str(r["day"]), dict(trucks=0, truck_min=0., turn_min=0., ships=0, ship_min=0.))
        d["trucks"] += 1
        d["truck_min"] += s / 60
        d["turn_min"] += (s + travel[r["job"]]) / 60
    for x in ships:
        d = days.setdefault(str(x["day"]), dict(trucks=0, truck_min=0., turn_min=0., ships=0, ship_min=0.))
        d["ships"] += 1
        d["ship_min"] += min(x["seconds"], TAU_SHIP_S) / 60
    truck = math.fsum(min(r["seconds"], TAU_TRUCK_S) for r in trucks) / 60
    turn = math.fsum(min(r["seconds"], TAU_TRUCK_S) + travel[r["job"]] for r in trucks) / 60
    ship = math.fsum(min(x["seconds"], TAU_SHIP_S) for x in ships) / 60
    return dict(trucks=len(trucks), ships=len(ships), truck_minutes=truck, turn_minutes=turn, ship_minutes=ship,
                weighted=truck + jes.pls.VESSEL_WEIGHT * ship, turn_min_per_truck=turn / len(trucks),
                ship_h_per_ship=ship / len(ships) / 60, days=dict(sorted(days.items(), key=lambda kv: int(kv[0]))))


def run(month, arm):
    folder = ROOT / "months" / str(month)
    info = read(folder / "input.json")
    travel = jes.exit_travel(folder / info["path"])
    runs_dir = ROOT / "runs" / f"{month}-{arm}"
    plan = read(OUT / "months.json")
    model = None if arm == "rule" else er.CJ_MODEL if arm == "cj" else REP_MODEL
    if model is not None and est.file_sha256(model) != (er.CJ_SHA if arm == "cj" else plan["rep_model_sha256"]):
        raise ValueError(f"The {arm} policy changed")
    started = time.monotonic()
    if arm == "rule":
        result, stopped = jes.replay(None, "SPT_UNGUARDED", info_path=folder / "input.json", manifest_dir=folder,
                                     folder=runs_dir)
    else:
        result, stopped = jes.replay(jes.rule_limit(ROOT / "runs" / f"{month}-rule" / "progress.json"), "trained",
                                     info_path=folder / "input.json", manifest_dir=folder, checkpoint=model,
                                     folder=runs_dir, stochastic=False, horizon=len(info["days"]) * jes.DAY_S,
                                     resolver_factory=jes.NoWaitPromotionResolver, inference_device="cpu")
    record = dict(month=month, arm=arm, seconds=time.monotonic() - started, input_sha256=info["sha256"],
                  model_sha256=None if model is None else est.file_sha256(model), stopped=stopped or None,
                  complete=bool(result and result["complete"]), loads=[d["load"] for d in info["days"]])
    if not stopped:
        record.update(jes.ledger(runs_dir, travel))
        record["capped"] = capped_ledger(runs_dir, travel)
    save(OUT / "runs" / f"{month}-{arm}.json", record)


def stage(month_list, workers):
    for arms in (("rule",), ("cj", "rep")):
        jobs = [(f"{m}/{a}", ["run", str(m), a], ROOT / "logs" / f"run-{m}-{a}.log") for m in month_list for a in arms
                if not (OUT / "runs" / f"{m}-{a}.json").exists()]
        failed = pool(jobs, workers)
        if failed:
            raise RuntimeError(f"Runs failed: {failed}")


def invalid(month):
    return all(not read(OUT / "runs" / f"{month}-{a}.json")["complete"] for a in ARMS)


def runs(workers):
    plan = read(OUT / "months.json")
    active, spares, dropped = list(plan["judged"]), list(plan["spares"]), []
    stage(active, workers)
    bad = [m for m in active if invalid(m)]
    while bad:
        dropped += bad
        active = [m for m in active if m not in bad]
        take, spares = spares[:len(bad)], spares[len(bad):]
        if not take:
            break
        stage(take, workers)
        active += take
        bad = [m for m in take if invalid(m)]
    save(OUT / "active.json", dict(months=active, invalid=dropped, spares_left=spares))


# ---------------------------------------------------------------- verdicts
def verdict(a, b):
    """Symmetric guard, then the YR-332-d month rule on the capped ledgers of the judged arm a and the rule b."""
    if a.get("stopped"):
        return dict(verdict="failed guard", reason="stopped at midnight")
    if a["unfinished_trucks"] > b["unfinished_trucks"] or a["unfinished_ships"] > b["unfinished_ships"]:
        return dict(verdict="failed guard", reason="more unfinished work than the rule")
    x, y = a["capped"], b["capped"]
    ratios = [(x["days"][str(d)]["turn_min"] / x["days"][str(d)]["trucks"])
              / (y["days"][str(d)]["turn_min"] / y["days"][str(d)]["trucks"])
              for d in cfj.WINDOW if str(d) in x["days"] and str(d) in y["days"]]
    out = dict(cfj.compare(x, y), max_daily_ratio=max(ratios))
    if max(ratios) > cfj.STOP_FACTOR:
        out.update(verdict="failed guard", reason="a window day above 3x the rule")
    return out


def summarize():
    act = read(OUT / "active.json")
    months_out = {}
    for m in act["months"]:
        arms = {a: read(OUT / "runs" / f"{m}-{a}.json") for a in ARMS}
        both = not (arms["rep"].get("stopped") or arms["cj"].get("stopped"))
        months_out[str(m)] = dict(
            rep_vs_rule=verdict(arms["rep"], arms["rule"]), cj_vs_rule=verdict(arms["cj"], arms["rule"]),
            rep_vs_cj=cfj.compare(arms["rep"]["capped"], arms["cj"]["capped"]) if both else None,
            uncapped_rep_vs_rule=cfj.compare(arms["rep"], arms["rule"]) if not arms["rep"].get("stopped") else None,
            arms={a: dict(complete=r["complete"], stopped=r.get("stopped"), unfinished_trucks=r.get("unfinished_trucks"),
                          unfinished_ships=r.get("unfinished_ships"),
                          capped=None if r.get("stopped") else dict(turn_min_per_truck=r["capped"]["turn_min_per_truck"],
                                                                    ship_h_per_ship=r["capped"]["ship_h_per_ship"]),
                          uncapped=None if r.get("stopped") else dict(turn_min_per_truck=r["turn_min_per_truck"],
                                                                      ship_h_per_ship=r["ship_h_per_ship"]))
                  for a, r in arms.items()})
    verdicts = [v["rep_vs_rule"]["verdict"] for v in months_out.values()]
    final = ("replicated" if len(verdicts) == NEEDED and verdicts.count("better") == NEEDED else
             "partly replicated" if verdicts.count("better") >= 2 and not {"worse", "failed guard"} & set(verdicts)
             else "not replicated")
    save(OUT / "summary.json", dict(months=months_out, verdicts=verdicts, final=final, invalid=act["invalid"]))
    for m, v in months_out.items():
        print(m, "rep", v["rep_vs_rule"]["verdict"], f"{100 * v['rep_vs_rule'].get('month_weighted_relative', float('nan')):+.2f}%",
              "| cj", v["cj_vs_rule"]["verdict"], f"{100 * v['cj_vs_rule'].get('month_weighted_relative', float('nan')):+.2f}%")
    print("final:", final, "invalid months:", act["invalid"])


def run_all(workers):
    months(workers)
    runs(workers)
    summarize()
    note("all done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["months", "runs", "all", "summarize", "build", "run"])
    parser.add_argument("a", nargs="?")
    parser.add_argument("b", nargs="?")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.command in ("build", "run"):
        torch.set_num_threads(1)
    if args.command == "months":
        months(args.workers)
    elif args.command == "runs":
        runs(args.workers)
    elif args.command == "all":
        run_all(args.workers)
    elif args.command == "summarize":
        summarize()
    elif args.command == "build":
        build(int(args.a))
    else:
        run(int(args.a), args.b)
