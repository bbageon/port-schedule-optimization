"""YR-332-cp: evolution strategies with a ship-guard rank; vessels not slower than the rule first, then shortest trucks.

Everything is YR-332-cn's (joint_es_training.py) except the rank (user decision 2026-12-04):

  feasible    vessel change <= 0 (totals over the generation's three inputs): ranked by truck change, ties by weighted
  infeasible  after every feasible candidate, ranked by vessel change, ties by weighted total
  unfinished or stopped candidates share the last rank

Same start (YR-332-cj generation 16), inputs, noise directions, optimizer, stop rule, validation inputs, development
month gate and reserved months. Generation 0 is identical to YR-332-cn's (same policy, directions and inputs), so its
stored replays are reused; later generations differ. Run with the frozen copy ../yr332-flat-fa00b1f9 as the working
directory.

  train [--workers N] | test | final [--workers N] | all [--workers N] | summarize | diagnose
  run <seed> <policy> | final-build <month> | final-run <month> <arm>     single jobs of the pool
"""
import argparse
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joint_es_training as jes  # noqa: E402  (imports es_training -> policy_level_search: frozen copy on sys.path)
import torch  # noqa: E402

est, pls = jes.est, jes.pls
FROZEN, REPO = jes.FROZEN, jes.REPO
CN_OUT, CN_ROOT = jes.OUT, jes.ROOT
OUT = REPO / "outputs/reports/yr332_ship_guard_es"
ROOT = REPO / "build/yr332_joint_turnaround/ship-guard-es"
GENERATIONS, PAIRS, NAMES, VALIDATE_AT = jes.GENERATIONS, jes.PAIRS, jes.NAMES, jes.VALIDATE_AT
SIGMA, LEARNING_RATE, BETAS = jes.SIGMA, jes.LEARNING_RATE, jes.BETAS
ARMS = ("rule", "es", "guard")
save, read, note = jes.save, jes.read, jes.note


def checkpoint_path(g):
    return ROOT / "models" / f"theta-{g:02d}.pt"


def adam_path(g):
    return ROOT / "models" / f"adam-{g:02d}.pt"


def record_path(seed, policy):
    """Rule screens and generation 0 are YR-332-cn's own replays (identical policy, directions and inputs)."""
    if policy == "rule" or policy.startswith("g00-") or policy == "final-00":
        return CN_OUT / "runs" / f"{seed}-{policy}.json"
    return OUT / "runs" / f"{seed}-{policy}.json"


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


# ---------------------------------------------------------------- one replay
def run_policy(seed, policy):
    base = CN_ROOT / "inputs" / str(seed)
    folder = ROOT / "runs" / f"{seed}-{policy}"
    parts = policy.split("-")
    g = int(parts[1]) if parts[0] == "final" else int(parts[0][1:])
    if g == 0:
        raise ValueError("Generation 0 is YR-332-cn's stored replay")
    model = checkpoint_path(g)
    move = None
    if parts[0] != "final" and parts[1] != "center":
        move = (g, int(parts[1][1:]), 1. if parts[2] == "p" else -1.)

    def factory(net, **kwargs):
        if move is not None:
            theta = est.get_vector(net)
            est.set_vector(net, theta + move[2] * SIGMA * jes.direction(move[0], move[1], theta.numel()))
        return jes.NoWaitPromotionResolver(net, **kwargs)
    started = time.monotonic()
    result, stopped = jes.replay(jes.rule_limit(CN_ROOT / "runs" / f"{seed}-rule" / "progress.json"), "trained",
                                 info_path=base / "input.json", manifest_dir=base, checkpoint=model, folder=folder,
                                 stochastic=False, horizon=pls.HORIZON, resolver_factory=factory, inference_device="cpu")
    record = dict(seed=seed, policy=policy, seconds=time.monotonic() - started, model_sha256=jes.file_sha256(model),
                  stopped=stopped or None)
    if stopped:
        record["complete"] = False
    else:
        import gzip
        import json
        trucks = [json.loads(x) for x in gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8")]
        ships = json.loads((folder / "ships.json").read_text(encoding="utf8"))
        record.update(complete=bool(result["complete"]), unfinished_trucks=sum(r["finish"] is None for r in trucks),
                      unfinished_ships=sum(s["finish"] is None for s in ships), **pls.costs(folder))
    save(OUT / "runs" / f"{seed}-{policy}.json", record)


# ---------------------------------------------------------------- ranking and training
def changes(seeds, policy):
    rule = {s: read(record_path(s, "rule")) for s in seeds}
    runs = {s: read(record_path(s, policy)) for s in seeds}
    if not all(r["complete"] for r in runs.values()):
        return dict(complete=False, truck=None, vessel=None, weighted=math.inf,
                    stopped={str(s): r.get("stopped") for s, r in runs.items() if r.get("stopped")})
    for s, r in runs.items():
        if (r["trucks"], r["ships"]) != (rule[s]["trucks"], rule[s]["ships"]):
            raise ValueError(f"Different completed workload on {s} for {policy}")
    truck = sum(r["truck_minutes"] for r in runs.values()) / sum(r["truck_minutes"] for r in rule.values()) - 1
    vessel = sum(r["ship_minutes"] for r in runs.values()) / sum(r["ship_minutes"] for r in rule.values()) - 1
    return dict(complete=True, truck=truck, vessel=vessel, weighted=sum(r["weighted"] for r in runs.values()),
                feasible=vessel <= 0, both_lower=truck < 0 and vessel < 0)


def rank_key(row):
    """Lower is better: feasible by truck change, then infeasible by vessel change, then unfinished."""
    if not row["complete"]:
        return (2, math.inf, math.inf)
    return (0, row["truck"], row["weighted"]) if row["feasible"] else (1, row["vessel"], row["weighted"])


def train(workers):
    plan = read(CN_OUT / "inputs.json")
    start = CN_ROOT / "models" / "theta-00.pt"
    if not checkpoint_path(0).exists():
        checkpoint_path(0).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(start, checkpoint_path(0))
    if jes.file_sha256(checkpoint_path(0)) != read(CN_OUT / "runs" / f"{plan['training'][0][0]}-g00-center.json")["model_sha256"]:
        raise ValueError("Generation 0 is not YR-332-cn's policy")
    for g in range(GENERATIONS + 1):
        record = OUT / "generations" / f"g{g:02d}.json"
        commands = []
        if g in VALIDATE_AT:
            commands += [(f"{s}/final-{g:02d}", ["run", str(s), f"final-{g:02d}"], ROOT / "logs" / f"{s}-final-{g:02d}.log")
                         for s in plan["validation"]]
        if g < GENERATIONS and not record.exists():
            for s in plan["training"][g]:
                commands += [(f"{s}/g{g:02d}-{n}", ["run", str(s), f"g{g:02d}-{n}"], ROOT / "logs" / f"{s}-g{g:02d}-{n}.log")
                             for n in ["center"] + NAMES]
        commands = [c for c in commands if not record_path(int(c[0].split("/")[0]), c[0].split("/")[1]).exists()]
        if commands:
            note(f"generation {g}: {len(commands)} runs pending")
            started = time.monotonic()
            failed = pool(commands, workers)
            if failed:
                raise RuntimeError(f"Runs failed in generation {g}: {failed}")
            note(f"generation {g}: runs took {(time.monotonic() - started) / 60:.1f} min")
        if g == GENERATIONS or record.exists():
            continue
        seeds = plan["training"][g]
        rows = {n: changes(seeds, f"g{g:02d}-{n}") for n in ["center"] + NAMES}
        theta = est.get_vector(jes.restore(checkpoint_path(g))[0])
        finished = [n for n in NAMES if rows[n]["complete"]]
        state = torch.load(adam_path(g)) if g > 0 else dict(m=torch.zeros_like(theta), v=torch.zeros_like(theta), t=0)
        if finished:
            utility = dict(zip(NAMES, est.centered_ranks([rank_key(rows[n]) for n in NAMES])))
            grad = torch.zeros_like(theta)
            for i in range(PAIRS):
                grad += (utility[f"d{i:02d}-p"] - utility[f"d{i:02d}-m"]) * jes.direction(g, i, theta.numel())
            grad /= PAIRS * SIGMA
            state = dict(t=state["t"] + 1, m=BETAS[0] * state["m"] + (1 - BETAS[0]) * grad,
                         v=BETAS[1] * state["v"] + (1 - BETAS[1]) * grad ** 2)
            m_hat, v_hat = state["m"] / (1 - BETAS[0] ** state["t"]), state["v"] / (1 - BETAS[1] ** state["t"])
            step = LEARNING_RATE * m_hat / (v_hat.sqrt() + 1e-8)
        else:
            grad = step = torch.zeros_like(theta)
        torch.save(state, adam_path(g + 1))
        est.write_checkpoint(checkpoint_path(g + 1), theta + step, template=jes.START)
        save(record, dict(
            generation=g, inputs=seeds, loads={str(s): plan["loads"][str(s)] for s in seeds}, center=rows["center"],
            feasible=sum(rows[n].get("feasible", False) for n in NAMES), both_lower=sum(rows[n].get("both_lower", False) for n in NAMES),
            unfinished=[n for n in NAMES if not rows[n]["complete"]], updated=bool(finished),
            best=min(NAMES, key=lambda n: rank_key(rows[n])), candidates=rows,
            gradient_norm=float(grad.norm()), step_norm=float(step.norm()), checkpoint_sha256=jes.file_sha256(checkpoint_path(g + 1))))
        c = rows["center"]
        note(f"generation {g}: center truck {100 * (c['truck'] or 0):+.2f}% vessel {100 * (c['vessel'] or 0):+.2f}%, "
             f"feasible {sum(rows[n].get('feasible', False) for n in NAMES)}/32, step {float(step.norm()):.3f}")
    note("training done")


# ---------------------------------------------------------------- development month and reserved months
def test_month():
    cfg = jes.setting(False)
    info = read(cfg["test"])
    travel = jes.exit_travel(Path(cfg["manifests"]) / info["path"])
    loads = [d["load"] for d in info["days"]]
    model = checkpoint_path(GENERATIONS)
    started = time.monotonic()
    result, stopped = jes.replay(jes.rule_limit(est.ROOT / "test" / "rule" / "progress.json"), "trained",
                                 info_path=cfg["test"], manifest_dir=cfg["manifests"], checkpoint=model,
                                 folder=ROOT / "test" / "guard", stochastic=False, horizon=cfg["horizon"],
                                 resolver_factory=jes.NoWaitPromotionResolver, inference_device="cpu")
    record = dict(name="guard", seconds=time.monotonic() - started, model_sha256=jes.file_sha256(model),
                  stopped=stopped or None, complete=bool(result and result["complete"]), loads=loads)
    if not stopped:
        record.update(jes.ledger(ROOT / "test" / "guard", travel))
    save(OUT / "evaluation" / "guard.json", record)
    for name in ("rule", "es"):
        save(OUT / "evaluation" / f"{name}.json", read(CN_OUT / "evaluation" / f"{name}.json"))


def development():
    paths = {n: OUT / "evaluation" / f"{n}.json" for n in ARMS}
    if not all(p.exists() for p in paths.values()):
        return None
    arms = {n: read(p) for n, p in paths.items()}
    verdict = jes.both(arms["guard"], arms["rule"])
    return dict(verdict="pass" if verdict == "both better" else "fail", guard_vs_rule_verdict=verdict,
                averages={n: {k: a.get(k) for k in ("turn_min_per_truck", "ship_h_per_ship", "weighted", "complete", "stopped")}
                          for n, a in arms.items()},
                guard_vs_rule=jes.compare(arms["guard"], arms["rule"]), es_vs_rule=jes.compare(arms["es"], arms["rule"]),
                guard_vs_es=jes.compare(arms["guard"], arms["es"]))


def reserved():
    return read(CN_OUT / "seeds.json")["months"]["reserved"]


def final_build(month):
    folder = ROOT / "final" / str(month)
    if (folder / "input.json").exists():
        return
    months = reserved()
    if month not in months:
        raise ValueError(f"{month} is not a reserved month")
    days = jes.plan_month(month)
    own = {d.seed for d in days}
    for other in list(jes.USED_MONTHS.values()) + [m for m in months if m != month]:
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
    if jes.file_sha256(target) != first["sha256"]:
        raise ValueError("Month file changed after building")
    save(folder / "input.json", dict(split="final", seed=month, days=[d.as_dict() for d in days],
                                     orders=sum(d.load for d in days), independent_builds=2, **first))


def final_run(month, arm):
    folder = ROOT / "final" / str(month)
    info = read(folder / "input.json")
    travel = jes.exit_travel(folder / info["path"])
    runs = ROOT / "final-runs" / f"{month}-{arm}"
    model = None if arm == "rule" else jes.START if arm == "es" else checkpoint_path(GENERATIONS)
    if arm == "es" and jes.file_sha256(model) != jes.START_SHA:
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
                  model_sha256=None if model is None else jes.file_sha256(model), stopped=stopped or None,
                  complete=bool(result and result["complete"]), loads=[d["load"] for d in info["days"]])
    if not stopped:
        record.update(jes.ledger(runs, travel))
    save(OUT / "final" / f"{month}-{arm}.json", record)


def final(workers):
    dev = development()
    if not dev or dev["verdict"] != "pass":
        raise RuntimeError("The reserved months are used only after a passed development month")
    months = reserved()
    stages = [[(f"build {m}", ["final-build", str(m)], ROOT / "logs" / f"final-build-{m}.log", ROOT / "final" / str(m) / "input.json")
               for m in months],
              [(f"{m}/rule", ["final-run", str(m), "rule"], ROOT / "logs" / f"final-{m}-rule.log", OUT / "final" / f"{m}-rule.json")
               for m in months],
              [(f"{m}/{a}", ["final-run", str(m), a], ROOT / "logs" / f"final-{m}-{a}.log", OUT / "final" / f"{m}-{a}.json")
               for m in months for a in ("es", "guard")]]
    for stage in stages:
        failed = pool([c[:3] for c in stage if not c[3].exists()], workers)
        if failed:
            raise RuntimeError(f"Final runs failed: {failed}")


def final_summary():
    months = reserved()
    paths = {(m, a): OUT / "final" / f"{m}-{a}.json" for m in months for a in ARMS}
    if not all(p.exists() for p in paths.values()):
        return None
    out = {}
    for m in months:
        arms = {a: read(paths[(m, a)]) for a in ARMS}
        out[str(m)] = dict(verdict=jes.both(arms["guard"], arms["rule"]), rule_finished=arms["rule"]["complete"],
                           averages={a: {k: r.get(k) for k in ("turn_min_per_truck", "ship_h_per_ship", "weighted", "complete", "stopped")}
                                     for a, r in arms.items()},
                           guard_vs_rule=jes.compare(arms["guard"], arms["rule"]), es_vs_rule=jes.compare(arms["es"], arms["rule"]),
                           guard_vs_es=jes.compare(arms["guard"], arms["es"]))
    verdicts = [v["verdict"] for v in out.values()]
    verdict = ("confirmed" if verdicts.count("both better") == 3
               else "partly confirmed" if verdicts.count("both better") == 2 and not {"both worse", "failed guard"} & set(verdicts)
               else "not confirmed")
    return dict(months=out, verdicts=verdicts, final=verdict)


def summarize():
    plan = read(CN_OUT / "inputs.json")
    report = dict(generations=[{k: v for k, v in read(p).items() if k not in ("candidates", "inputs")}
                               for p in sorted((OUT / "generations").glob("g*.json"))])
    report["validation"] = {str(g): changes(plan["validation"], f"final-{g:02d}") for g in VALIDATE_AT
                            if all(record_path(s, f"final-{g:02d}").exists() for s in plan["validation"])}
    report["development_month"] = development()
    report["final"] = final_summary()
    save(OUT / "summary.json", report)
    for g, v in report["validation"].items():
        print(f"validation {g}: truck {100 * (v['truck'] or 0):+.2f}% vessel {100 * (v['vessel'] or 0):+.2f}%")
    if report["development_month"]:
        print("development month:", report["development_month"]["verdict"], report["development_month"]["averages"])
    if report["final"]:
        print("final:", report["final"]["verdicts"], report["final"]["final"])


def run_all(workers):
    train(workers)
    if not (OUT / "evaluation" / "guard.json").exists():
        if pool([("test", ["test"], ROOT / "logs" / "test.log")], 1):
            raise RuntimeError("Development month run failed")
    dev = development()
    note(f"development month: {dev['verdict']}")
    if dev["verdict"] == "pass":
        final(workers)
    else:
        note("reserved months not used: the development month did not pass")
    summarize()
    note("all done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "train", "test", "final", "final-build", "final-run", "all", "summarize"])
    parser.add_argument("a", nargs="?")
    parser.add_argument("b", nargs="?")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.command in ("run", "test", "final-build", "final-run"):
        torch.set_num_threads(1)
    if args.command == "run":
        run_policy(int(args.a), args.b)
    elif args.command == "train":
        train(args.workers)
    elif args.command == "test":
        test_month()
    elif args.command == "final":
        final(args.workers)
    elif args.command == "final-build":
        final_build(int(args.a))
    elif args.command == "final-run":
        final_run(int(args.a), args.b)
    elif args.command == "all":
        run_all(args.workers)
    else:
        summarize()
