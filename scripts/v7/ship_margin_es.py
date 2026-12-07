"""YR-332-ct: evolution strategies with the redefined ship-slack input (ship_margin_feature), YR-332-cj's recipe.

Recipe = YR-332-cj (es_training.py): rule-imitation start, weighted-cost ranks (truck + 67 x ship, the score), 16
pairs, sigma 0.032, Adam 0.01, 16 generations, cj's 48 training and 2 validation inputs and cj's noise seed, so
every generation tries the same directions as cj (a paired run). Only input slot 3 changes: its meaning
(ship_margin_feature) and its first-layer weights, set to zero in the start network. cj's rule runs on the same
inputs are reused (the rule does not read the policy input). Run with the frozen copy ../yr332-flat-fa00b1f9 as the
working directory (PYTHONPATH=src), like YR-332-cj.

  prepare | check | train [--workers N] | test | final [--workers N] | all [--workers N] | summarize
  run <seed> <policy> | final-run <month> <arm>        single jobs of the pool
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import es_training as est  # noqa: E402  (frozen copy first on sys.path)

CJ = dict(out=est.OUT, root=est.ROOT, start=est.START, start_sha=est.START_SHA, noise=est.NOISE_SEED,
          model=est.checkpoint_path(est.GENERATIONS))           # read before anything patches es_training
import replication_reevaluation as rr  # noqa: E402  (months, capped ledgers, symmetric verdict)
import joint_es_training as jes  # noqa: E402
import confirmation_judgment as cfj  # noqa: E402
import month_crane_replay as mcr  # noqa: E402
import ship_margin_feature as smf  # noqa: E402
import torch  # noqa: E402

REPO, FROZEN = est.REPO, est.FROZEN
OUT = REPO / "outputs/reports/yr332_ship_margin_es"
ROOT = REPO / "build/yr332_joint_turnaround/ship-margin-es"
START = ROOT / "models" / "start-slot3-zero.pt"
CJ_SHA = rr.er.CJ_SHA
ARMS = ("rule", "cj", "ct")
GAP_LIMIT = 0.010            # stage 1: |zeroed start - cj start| on the development month, rule-relative weighted cost
SATURATION_LIMIT = 0.50      # stage 2: contested steps whose smallest new ship value sits at the cap
CONSISTENCY_MIN = 0.99       # stage 2: stopped crane that is its ship's slowest -> new value 0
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


def patch_est():
    """es_training's functions read these module globals at call time."""
    est.OUT, est.ROOT, est.NOISE_SEED, est.pool, est.START = OUT, ROOT, CJ["noise"], pool, START
    if START.exists():
        est.START_SHA = est.file_sha256(START)


patch_est()


# ---------------------------------------------------------------- stage 1 setup
def prepare():
    if (OUT / "setup.json").exists():
        return
    if est.file_sha256(CJ["start"]) != CJ["start_sha"]:
        raise ValueError("cj's start network changed")
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CJ["out"] / "inputs.json", OUT / "inputs.json")
    plan = read(OUT / "inputs.json")
    seeds = [s for group in plan["training"] for s in group] + plan["validation"]
    for s in seeds:
        (OUT / "runs").mkdir(parents=True, exist_ok=True)
        shutil.copy2(CJ["out"] / "runs" / f"{s}-rule.json", OUT / "runs" / f"{s}-rule.json")
    ROOT.mkdir(parents=True, exist_ok=True)
    if not (ROOT / "inputs").exists():                       # cj's built inputs, read in place
        subprocess.run(["cmd", "/c", "mklink", "/J", str(ROOT / "inputs"), str(CJ["root"] / "inputs")],
                       check=True, capture_output=True)
    obj = torch.load(CJ["start"], map_location="cpu", weights_only=False)
    weight = obj["state_dict"]["embedding.weight"]
    if tuple(weight.shape) != (32, 10):
        raise ValueError(f"Unexpected first layer {tuple(weight.shape)}")
    before = float(weight[:, smf.SLOT].abs().sum())
    weight[:, smf.SLOT] = 0.0
    START.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, START)
    patch_est()
    save(OUT / "setup.json", dict(
        start=START.name, start_sha256=est.file_sha256(START), cj_start_sha256=CJ["start_sha"], slot=smf.SLOT,
        slot_abs_sum_before=before, noise_seed=CJ["noise"], training=plan["training"], validation=plan["validation"],
        rule_runs_copied=len(seeds), cj_model_sha256=CJ_SHA,
        code=subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip(),
        frozen=subprocess.run(["git", "rev-parse", "HEAD"], cwd=FROZEN, capture_output=True, text=True).stdout.strip(),
        feature_sha256=est.file_sha256(Path(smf.__file__)), script_sha256=est.file_sha256(Path(__file__))))
    note("prepared: cj plan, rule runs and inputs reused; slot 3 zeroed in the start network")


# ---------------------------------------------------------------- stages 1-2 check (development month, no training)
def check():
    if (OUT / "check.json").exists():
        return
    smf.install(mcr)
    smf.collector = smf.Collector()
    cfg = est.setting(False)
    folder = ROOT / "check" / "start-zeroed"
    result = mcr.run("trained", False, info_path=cfg["test"], manifest_dir=cfg["manifests"], checkpoint=START,
                     folder=folder, stochastic=False, horizon=cfg["horizon"],
                     resolver_factory=est.NoWaitPromotionResolver, inference_device="cpu")
    costs = est.pls.costs(folder)
    rule, start = read(CJ["out"] / "evaluation" / "rule.json"), read(CJ["out"] / "evaluation" / "start.json")
    gap = (costs["weighted"] - start["weighted"]) / rule["weighted"]
    stats = smf.collector.summary()
    gates = dict(start_gap=abs(gap) <= GAP_LIMIT,
                 saturation=stats["new_at_cap_share"] is not None and stats["new_at_cap_share"] < SATURATION_LIMIT,
                 consistency=(stats["stopped_slowest_candidates"] == 0
                              or stats["stopped_slowest_zero_share"] >= CONSISTENCY_MIN),
                 values=stats["bad_values"] == 0)
    save(OUT / "check.json", dict(complete=bool(result["complete"]), weighted=costs["weighted"],
                                  cj_start_weighted=start["weighted"], rule_weighted=rule["weighted"], gap=gap,
                                  stats=stats, gates=gates, passed=all(gates.values())))
    note(f"check: gap {100 * gap:+.2f} points, at cap {stats['new_at_cap_share']}, gates {gates}")


# ---------------------------------------------------------------- stage 4: development month, reserved months
def test():
    smf.install(mcr)
    est.test_month("es")


def final_run(month, arm):
    folder = rr.ROOT / "months" / str(month)
    info = read(folder / "input.json")
    travel = jes.exit_travel(folder / info["path"])
    runs_dir = ROOT / "final-runs" / f"{month}-{arm}"
    model = None if arm == "rule" else CJ["model"] if arm == "cj" else est.checkpoint_path(est.GENERATIONS)
    if arm == "cj" and est.file_sha256(model) != CJ_SHA:
        raise ValueError("The cj policy changed")
    if arm == "ct":
        smf.install(mcr)
    started = time.monotonic()
    if arm == "rule":
        result, stopped = jes.replay(None, "SPT_UNGUARDED", info_path=folder / "input.json", manifest_dir=folder,
                                     folder=runs_dir)
    else:
        result, stopped = jes.replay(jes.rule_limit(ROOT / "final-runs" / f"{month}-rule" / "progress.json"), "trained",
                                     info_path=folder / "input.json", manifest_dir=folder, checkpoint=model,
                                     folder=runs_dir, stochastic=False, horizon=len(info["days"]) * jes.DAY_S,
                                     resolver_factory=jes.NoWaitPromotionResolver, inference_device="cpu")
    record = dict(month=month, arm=arm, seconds=time.monotonic() - started, input_sha256=info["sha256"],
                  model_sha256=None if model is None else est.file_sha256(model), stopped=stopped or None,
                  complete=bool(result and result["complete"]), loads=[d["load"] for d in info["days"]])
    if not stopped:
        record.update(jes.ledger(runs_dir, travel))
        record["capped"] = rr.capped_ledger(runs_dir, travel)
    save(OUT / "final" / f"{month}-{arm}.json", record)


def final_stage(month_list, workers):
    for arms in (("rule",), ("cj", "ct")):
        jobs = [(f"{m}/{a}", ["final-run", str(m), a], ROOT / "logs" / f"final-{m}-{a}.log") for m in month_list
                for a in arms if not (OUT / "final" / f"{m}-{a}.json").exists()]
        failed = pool(jobs, workers)
        if failed:
            raise RuntimeError(f"Final runs failed: {failed}")


def final(workers):
    if not read(OUT / "check.json")["passed"]:
        raise RuntimeError("Stage 2 check did not pass")
    rule, ct = read(CJ["out"] / "evaluation" / "rule.json"), read(OUT / "evaluation" / "es.json")
    # 12/07 user criteria (before any development or reserved month result): the gate is the total cost
    lower = ct["weighted"] < rule["weighted"]
    both = (ct["truck_minutes"] / ct["trucks"] < rule["truck_minutes"] / rule["trucks"]
            and ct["ship_minutes"] / ct["ships"] < rule["ship_minutes"] / rule["ships"])
    save(OUT / "development-gate.json", dict(total_cost_lower_than_rule=lower, both_shorter_report_only=both))
    if not lower:
        note("development month: total cost not lower than the rule; reserved months not run")
        return
    plan = read(rr.OUT / "months.json")
    active, spares, dropped = list(plan["judged"]), list(plan["spares"]), []

    def invalid(m):
        return all(not read(OUT / "final" / f"{m}-{a}.json")["complete"] for a in ARMS)
    final_stage(active, workers)
    bad = [m for m in active if invalid(m)]
    while bad:
        dropped += bad
        active = [m for m in active if m not in bad]
        take, spares = spares[:len(bad)], spares[len(bad):]
        if not take:
            break
        final_stage(take, workers)
        active += take
        bad = [m for m in take if invalid(m)]
    save(OUT / "final-months.json", dict(months=active, invalid=dropped))


def summarize():
    report = {}
    if (OUT / "check.json").exists():
        report["check"] = read(OUT / "check.json")
    plan = read(OUT / "inputs.json") if (OUT / "inputs.json").exists() else None
    if plan:
        report["validation"] = {}
        for g in est.VALIDATE_AT:
            rows = [OUT / "runs" / f"{s}-final-{g:02d}.json" for s in plan["validation"]]
            cj_rows = [CJ["out"] / "runs" / f"{s}-final-{g:02d}.json" for s in plan["validation"]]
            if all(r.exists() for r in rows):
                rule = sum(read(OUT / "runs" / f"{s}-rule.json")["weighted"] for s in plan["validation"])
                ct = sum(read(r)["weighted"] for r in rows)
                cj = sum(read(r)["weighted"] for r in cj_rows) if all(r.exists() for r in cj_rows) else None
                report["validation"][str(g)] = dict(ct_vs_rule=(ct - rule) / rule,
                                                    cj_vs_rule=None if cj is None else (cj - rule) / rule)
    if (OUT / "evaluation" / "es.json").exists():
        rows = dict(rule=read(CJ["out"] / "evaluation" / "rule.json"), cj=read(CJ["out"] / "evaluation" / "es.json"),
                    ct=read(OUT / "evaluation" / "es.json"))
        report["development_month"] = {n: dict(truck_min_per_truck=r["truck_minutes"] / r["trucks"],
                                               ship_h_per_ship=r["ship_minutes"] / r["ships"] / 60,
                                               vs_rule=(r["weighted"] - rows["rule"]["weighted"]) / rows["rule"]["weighted"],
                                               vs_cj=(r["weighted"] - rows["cj"]["weighted"]) / rows["cj"]["weighted"])
                                       for n, r in rows.items()}
    if (OUT / "final-months.json").exists():
        months = {}
        for m in read(OUT / "final-months.json")["months"]:
            arms = {a: read(OUT / "final" / f"{m}-{a}.json") for a in ARMS}
            ok = not arms["ct"].get("stopped")
            verdict = rr.verdict(arms["ct"], arms["rule"])
            months[str(m)] = dict(
                total_cost_lower=ok and verdict["verdict"] != "failed guard"
                and arms["ct"]["capped"]["weighted"] < arms["rule"]["capped"]["weighted"],
                ct_vs_rule_total=None if not ok else arms["ct"]["capped"]["weighted"] / arms["rule"]["capped"]["weighted"] - 1,
                ct_vs_cj_total=None if not ok or arms["cj"].get("stopped")
                else arms["ct"]["capped"]["weighted"] / arms["cj"]["capped"]["weighted"] - 1,
                ct_vs_rule=verdict, cj_vs_rule=rr.verdict(arms["cj"], arms["rule"]),
                ct_vs_cj=cfj.compare(arms["ct"]["capped"], arms["cj"]["capped"]) if ok and not arms["cj"].get("stopped") else None,
                both_shorter=ok and (arms["ct"]["capped"]["turn_min_per_truck"] < arms["rule"]["capped"]["turn_min_per_truck"]
                                     and arms["ct"]["capped"]["ship_h_per_ship"] < arms["rule"]["capped"]["ship_h_per_ship"]),
                averages={a: None if r.get("stopped") else dict(turn_min_per_truck=r["capped"]["turn_min_per_truck"],
                                                                ship_h_per_ship=r["capped"]["ship_h_per_ship"],
                                                                unfinished_trucks=r["unfinished_trucks"],
                                                                unfinished_ships=r["unfinished_ships"])
                          for a, r in arms.items()})
        hits = sum(v["total_cost_lower"] for v in months.values())     # 12/07 user criterion 1
        report["reserved_months"] = dict(months=months, final=("lower than the rule" if hits == 3 else
                                                              "partly" if hits == 2 else "not shown"))
    save(OUT / "summary.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "check"}, indent=1)[:4000])


def run_all(workers):
    prepare()
    est.train(workers)
    if not (OUT / "evaluation" / "es.json").exists():
        if pool([("test", ["test"], ROOT / "logs" / "test.log")], 1):
            raise RuntimeError("Development month run failed")
    final(workers)
    summarize()
    note("all done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "check", "train", "test", "final", "all", "summarize",
                                            "run", "final-run"])
    parser.add_argument("a", nargs="?")
    parser.add_argument("b", nargs="?")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.command in ("run", "final-run", "check", "test"):
        torch.set_num_threads(1)
    if args.command == "prepare":
        prepare()
    elif args.command == "check":
        check()
    elif args.command == "train":
        est.train(args.workers)
    elif args.command == "test":
        test()
    elif args.command == "final":
        final(args.workers)
    elif args.command == "all":
        run_all(args.workers)
    elif args.command == "summarize":
        summarize()
    elif args.command == "run":
        smf.install(mcr)
        est.run_policy(int(args.a), args.b)
    else:
        final_run(int(args.a), args.b)
