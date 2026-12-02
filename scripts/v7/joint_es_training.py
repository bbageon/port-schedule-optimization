"""YR-332-cn: evolution strategies toward lower truck AND vessel times; a candidate's rank is the worse of the two changes.

Start: YR-332-cj's generation-16 policy (confirmed against the rule in YR-332-d). The network, its inputs and the
evolution-strategies settings are YR-332-cj's (16 pairs, sigma 0.032, Adam 0.01, 16 generations, three new three-day
inputs per generation); the optimizer state starts fresh. Two things change (user decision 2026-12-02):

  1. rank: score = max(truck change, vessel change) against the classic shortest-job rule (no 24-minute promotion) on
     the generation's inputs, change = candidate total / rule total - 1 (truck: gate in -> job done; vessel: work
     start -> last quay job). Ties go by the weighted total; unfinished or stopped candidates share the last rank.
  2. training inputs: three-day inputs whose daily loads are drawn with the month generator's own weights
     (plan_month), not 7,500 trucks every day.

A replay stops at a midnight when its unfinished trucks exceed 3 x max(the rule's at that midnight on the same input,
100); it then counts as unfinished. Run with the frozen copy ../yr332-flat-fa00b1f9 as the working directory.

  seeds                    training seeds (diagnostic band) and three reserved final months, by a repository scan
  inputs [--workers N]     build the inputs and screen them with the rule
  train [--workers N]      the generations (resumable) with the scheduled validation runs
  test                     development month (12204201): the final policy; YR-332-cj's rule and policy ledgers as references
  final [--workers N]      reserved months: rule, YR-332-cj policy, final policy (only after a passed development month)
  all [--workers N]        inputs, train, test, final if the development month passed, summarize
  summarize                training curve, validation, development month and final verdicts
  build <seed> | run <seed> <policy> | final-build <month> | final-run <month> <arm>     single jobs of the pool
"""
import argparse
import gzip
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import es_training as est  # noqa: E402  (imports policy_level_search, which puts the frozen copy first on sys.path)
import torch  # noqa: E402
import month_crane_replay  # noqa: E402
from joint_turnaround_train import setting  # noqa: E402
from month_crane_input import build  # noqa: E402
from value_stability import restore  # noqa: E402
from yard_rl.v7.crane.no_wait_promotion import NoWaitPromotionResolver  # noqa: E402
from yard_rl.v7.ppo.continuous import make_plan  # noqa: E402
from yard_rl.v7.stage.month import DAY_S, plan_month  # noqa: E402
from yard_rl.v7.stage.seed_bundle import file_sha256  # noqa: E402

pls = est.pls
FROZEN, REPO = est.FROZEN, est.REPO
OUT = REPO / "outputs/reports/yr332_joint_es"
ROOT = REPO / "build/yr332_joint_turnaround/joint-es"
START = est.checkpoint_path(est.GENERATIONS)        # YR-332-cj generation 16
START_SHA = "8d8002bde31e14eb3fac782659419bb036b4d84668bae73bc96ec65b93e20e9a"
GENERATIONS, PAIRS, PER_GENERATION, VALIDATION = 16, 16, 3, 6
SIGMA, LEARNING_RATE, BETAS = est.SIGMA, est.LEARNING_RATE, est.BETAS
NOISE_SEED, SHUFFLE_SEED = 33212000, 33212100
VALIDATE_AT = (0, 4, 8, 12, 16)
FIRST_SCREEN, MORE_SCREEN, KEPT_SEEDS = 80, 20, 140
STOP_FACTOR, STOP_FLOOR = 3, 100
BAND = (9_900_000, 9_996_999)                       # make_plan: diagnostic band with three day seeds inside it
MONTH_CANDIDATES = (12804801, 12904901, 13005001, 13105101, 13205201)
USED_MONTHS = {"bh": 9400777, "training": 12104101, "development test": 12204201,
               "confirmation 1": 12304301, "confirmation 2": 12404401, "confirmation 3": 12504501}
ARMS = ("rule", "es", "joint")
NAMES = [f"d{i:02d}-{x}" for i in range(PAIRS) for x in "pm"]
WINDOW = range(2, 30)
SCAN_ROOTS = ("src", "scripts", ".claude", "docs", "outputs", "build")
SUFFIXES = {".json", ".jsonl", ".py", ".md", ".csv", ".yaml", ".yml", ".txt", ".log"}
NUMBER = re.compile(rb"(?<![0-9])(?<![0-9]\.)[0-9]{7,9}(?![0-9])(?!\.[0-9])")
save, read, note = est.save, est.read, est.note


def checkpoint_path(g):
    return ROOT / "models" / f"theta-{g:02d}.pt"


def direction(g, i, size):
    return torch.randn(size, generator=torch.Generator().manual_seed(NOISE_SEED + 1000 * g + i))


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


# ---------------------------------------------------------------- seeds and reserved months
def scan(wanted):
    """Whole integers in the repository's uncompressed text files that `wanted` keeps (this task's files excluded)."""
    found, files, size, unreadable = set(), 0, 0, []
    own = Path(__file__).resolve()
    paths = [p for root in SCAN_ROOTS for p in (REPO / root).rglob("*") if p.suffix in SUFFIXES]
    paths += list(REPO.glob("*.md"))
    for p in paths:
        if not p.is_file() or p.resolve() == own or OUT in p.parents or ROOT in p.parents:
            continue
        try:
            data = p.read_bytes()
        except OSError:
            unreadable.append(p.relative_to(REPO).as_posix())
            continue
        found |= {v for v in map(int, NUMBER.findall(data)) if wanted(v)}
        files, size = files + 1, size + len(data)
    return found, dict(files=files, bytes=size, unreadable=unreadable)


def seeds():
    if (OUT / "seeds.json").exists():
        raise FileExistsError("Seeds and months are fixed already")
    months = {c: {c, *(d.seed for d in plan_month(c))} for c in MONTH_CANDIDATES}
    month_values = set().union(*months.values())
    found, stats = scan(lambda v: BAND[0] <= v <= BAND[1] + 3000 or v in month_values)
    order = list(range(BAND[0], BAND[1] + 1))
    random.Random(SHUFFLE_SEED).shuffle(order)
    kept, taken = [], set()
    for s in order:
        own = {s + 1000 * k for k in range(4)}
        if own & found or own & taken:
            continue
        kept.append(s)
        taken |= own
        if len(kept) == KEPT_SEEDS:
            break
    used = {s for m in USED_MONTHS.values() for s in (m, *(d.seed for d in plan_month(m)))}
    rows, reserved = [], []
    for c in MONTH_CANDIDATES:
        clash, hit = sorted(months[c] & used), sorted(months[c] & found)
        free = not clash and not hit and not any(months[c] & months[r] for r in reserved)
        if free and len(reserved) < 3:
            reserved.append(c)
        rows.append(dict(seed=c, free=free, overlaps_used_months=clash, found_in_files=hit, reserved=c in reserved))
    if len(reserved) < 3:
        raise ValueError("Not enough free month candidates")
    save(OUT / "seeds.json", dict(
        rule=(f"training: random.Random({SHUFFLE_SEED}) shuffle of {BAND[0]}..{BAND[1]}; keep a seed when it and its "
              "three day seeds (seed + 1000 x day) appear nowhere in the scanned files and avoid the seeds kept before; "
              f"first {KEPT_SEEDS} kept, screened in this order. months: first three free candidates in the listed "
              "order (month seed and 30 day seeds not in the files, not overlapping used months)"),
        training_seeds=kept, months=dict(candidates=rows, reserved=reserved, used_months=USED_MONTHS,
                                         use="YR-332-cn final judgment only, after a passed development month"),
        scan=dict(roots=list(SCAN_ROOTS) + ["*.md at the root"], suffixes=sorted(SUFFIXES), **stats,
                  band_values_found=sum(BAND[0] <= v <= BAND[1] + 3000 for v in found), compressed_files="not scanned"),
        code=subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip(),
        script_sha256=file_sha256(Path(__file__))))
    note(f"seeds: {len(kept)} kept, months reserved {reserved}, scanned {stats['files']} files")


# ---------------------------------------------------------------- inputs
def build_input(seed):
    base = ROOT / "inputs" / str(seed)
    if (base / "input.json").exists():
        return
    base.mkdir(parents=True, exist_ok=True)
    days = make_plan(seed, 3)                        # no load given: daily loads drawn with the month generator's weights
    with TemporaryDirectory(dir=base) as tmp:
        path = Path(tmp) / "input.json.gz"
        stamp = build(seed, days, path)
        path.replace(base / "input.json.gz")
    save(base / "input.json", dict(**stamp, seed=seed, days=[d.as_dict() for d in days]))


def inputs(workers):
    if (OUT / "inputs.json").exists():
        return
    order = read(OUT / "seeds.json")["training_seeds"]
    need = GENERATIONS * PER_GENERATION + VALIDATION
    screened, passed = [], []
    while len(passed) < need:
        take = order[len(screened):len(screened) + (MORE_SCREEN if screened else FIRST_SCREEN)]
        if not take:
            raise RuntimeError(f"Only {len(passed)} inputs passed the screen; {need} needed")
        # A seed the generator cannot build (e.g. no compatible initial slot) is skipped and recorded (amendment
        # 2026-12-02, before any policy run: 1 of the first 80).
        pool([(f"build {s}", ["build", str(s)], ROOT / "logs" / f"build-{s}.log") for s in take
              if not (ROOT / "inputs" / str(s) / "input.json").exists()], workers)
        built = [s for s in take if (ROOT / "inputs" / str(s) / "input.json").exists()]
        failed = pool([(f"{s}/rule", ["run", str(s), "rule"], ROOT / "logs" / f"{s}-rule.log") for s in built
                       if not (OUT / "runs" / f"{s}-rule.json").exists()], workers)
        if failed:
            raise RuntimeError(f"Screen runs failed: {failed}")
        screened += take
        passed = [s for s in screened if (OUT / "runs" / f"{s}-rule.json").exists()
                  and read(OUT / "runs" / f"{s}-rule.json")["complete"]]
    passed = passed[:need]
    unbuilt = [s for s in screened if not (ROOT / "inputs" / str(s) / "input.json").exists()]
    save(OUT / "inputs.json", dict(
        screened=len(screened),
        build_failed={str(s): (ROOT / "logs" / f"build-{s}.log").read_text(encoding="utf8").strip().splitlines()[-1]
                      for s in unbuilt},
        build_failed_loads={str(s): [d.load for d in make_plan(s, 3)] for s in unbuilt},
        rule_unfinished=[s for s in screened if s not in unbuilt and not read(OUT / "runs" / f"{s}-rule.json")["complete"]],
        training=[passed[PER_GENERATION * g:PER_GENERATION * (g + 1)] for g in range(GENERATIONS)],
        validation=passed[GENERATIONS * PER_GENERATION:],
        loads={str(s): [d["load"] for d in read(ROOT / "inputs" / str(s) / "input.json")["days"]]
               for s in screened if s not in unbuilt}))
    note(f"inputs: {len(passed)} used, {len(screened)} screened")


# ---------------------------------------------------------------- one replay, stopped when it blows up
class StopReplay(BaseException):
    """Raised from the midnight snapshot; a BaseException so that no policy wrapper turns it into a wait."""


def rule_limit(progress):
    backlog = {int(r["day"]): int(r["unfinished"]) for r in read(progress)["daily"]}
    return lambda day: STOP_FACTOR * max(backlog.get(day, 0), STOP_FLOOR)


def replay(limit, arm, **kwargs):
    original, stopped = month_crane_replay.save, {}

    def watch(path, data):
        original(path, data)
        if limit is not None and Path(path).name == "progress.json" and data.get("daily"):
            row = data["daily"][-1]
            cap = limit(int(row["day"]))
            if row["unfinished"] > cap:
                stopped.update(day=int(row["day"]), unfinished=int(row["unfinished"]), cap=cap)
                raise StopReplay
    month_crane_replay.save = watch
    try:
        return month_crane_replay.run(arm, False, **kwargs), None
    except StopReplay:
        return None, stopped
    finally:
        month_crane_replay.save = original


def run_policy(seed, policy):
    base = ROOT / "inputs" / str(seed)
    folder = ROOT / "runs" / f"{seed}-{policy}"
    started = time.monotonic()
    model = None
    if policy == "rule":
        result, stopped = replay(None, "SPT_UNGUARDED", info_path=base / "input.json", manifest_dir=base, folder=folder)
    else:
        parts = policy.split("-")
        g = int(parts[1]) if parts[0] == "final" else int(parts[0][1:])
        model = checkpoint_path(g)
        move = None
        if parts[0] != "final" and parts[1] != "center":
            move = (g, int(parts[1][1:]), 1. if parts[2] == "p" else -1.)

        def factory(net, **kwargs):
            if move is not None:
                theta = est.get_vector(net)
                est.set_vector(net, theta + move[2] * SIGMA * direction(move[0], move[1], theta.numel()))
            return NoWaitPromotionResolver(net, **kwargs)
        result, stopped = replay(rule_limit(ROOT / "runs" / f"{seed}-rule" / "progress.json"), "trained",
                                 info_path=base / "input.json", manifest_dir=base, checkpoint=model, folder=folder,
                                 stochastic=False, horizon=pls.HORIZON, resolver_factory=factory, inference_device="cpu")
    record = dict(seed=seed, policy=policy, seconds=time.monotonic() - started,
                  model_sha256=None if model is None else file_sha256(model), stopped=stopped or None)
    if stopped:
        record["complete"] = False
    else:
        trucks = [json.loads(x) for x in gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8")]
        ships = json.loads((folder / "ships.json").read_text(encoding="utf8"))
        record.update(complete=bool(result["complete"]), unfinished_trucks=sum(r["finish"] is None for r in trucks),
                      unfinished_ships=sum(s["finish"] is None for s in ships), **pls.costs(folder))
    if policy == "rule":
        record["backlog"] = {str(r["day"]): r["unfinished"] for r in read(folder / "progress.json")["daily"]}
    save(OUT / "runs" / f"{seed}-{policy}.json", record)


# ---------------------------------------------------------------- training
def changes(seeds, policy):
    """Truck and vessel change of one policy against the rule, totals over the inputs; None when any run is unfinished."""
    rule = {s: read(OUT / "runs" / f"{s}-rule.json") for s in seeds}
    runs = {s: read(OUT / "runs" / f"{s}-{policy}.json") for s in seeds}
    if not all(r["complete"] for r in runs.values()):
        return dict(complete=False, score=math.inf, weighted=math.inf, truck=None, vessel=None,
                    stopped={str(s): r["stopped"] for s, r in runs.items() if r.get("stopped")})
    for s, r in runs.items():
        if (r["trucks"], r["ships"]) != (rule[s]["trucks"], rule[s]["ships"]):
            raise ValueError(f"Different completed workload on {s} for {policy}")
    truck = sum(r["truck_minutes"] for r in runs.values()) / sum(r["truck_minutes"] for r in rule.values()) - 1
    vessel = sum(r["ship_minutes"] for r in runs.values()) / sum(r["ship_minutes"] for r in rule.values()) - 1
    return dict(complete=True, score=max(truck, vessel), weighted=sum(r["weighted"] for r in runs.values()),
                truck=truck, vessel=vessel, both_lower_inputs=sum(
                    runs[s]["truck_minutes"] < rule[s]["truck_minutes"] and runs[s]["ship_minutes"] < rule[s]["ship_minutes"]
                    for s in seeds))


def adam_path(g):
    return ROOT / "models" / f"adam-{g:02d}.pt"


def train(workers):
    plan = read(OUT / "inputs.json")
    if file_sha256(START) != START_SHA:
        raise ValueError("The start policy changed")
    if not checkpoint_path(0).exists():
        est.write_checkpoint(checkpoint_path(0), est.get_vector(restore(START)[0]), template=START)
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
        commands = [c for c in commands if not (OUT / "runs" / f"{c[0].replace('/', '-')}.json").exists()]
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
        theta = est.get_vector(restore(checkpoint_path(g))[0])
        finished = [n for n in NAMES if rows[n]["complete"]]
        if finished:
            utility = dict(zip(NAMES, est.centered_ranks([(rows[n]["score"], rows[n]["weighted"]) for n in NAMES])))
            grad = torch.zeros_like(theta)
            for i in range(PAIRS):
                grad += (utility[f"d{i:02d}-p"] - utility[f"d{i:02d}-m"]) * direction(g, i, theta.numel())
            grad /= PAIRS * SIGMA
            state = torch.load(adam_path(g)) if g > 0 else dict(m=torch.zeros_like(theta), v=torch.zeros_like(theta), t=0)
            state = dict(t=state["t"] + 1, m=BETAS[0] * state["m"] + (1 - BETAS[0]) * grad,
                         v=BETAS[1] * state["v"] + (1 - BETAS[1]) * grad ** 2)
            m_hat, v_hat = state["m"] / (1 - BETAS[0] ** state["t"]), state["v"] / (1 - BETAS[1] ** state["t"])
            step = LEARNING_RATE * m_hat / (v_hat.sqrt() + 1e-8)           # ascent on the rank utility
        else:                                                              # no finished candidate: no update
            state = torch.load(adam_path(g)) if g > 0 else dict(m=torch.zeros_like(theta), v=torch.zeros_like(theta), t=0)
            grad = step = torch.zeros_like(theta)
        torch.save(state, adam_path(g + 1))
        est.write_checkpoint(checkpoint_path(g + 1), theta + step, template=START)
        scores = sorted(rows[n]["score"] for n in NAMES)
        save(record, dict(
            generation=g, inputs=seeds, loads={str(s): plan["loads"][str(s)] for s in seeds}, center=rows["center"],
            best_score=scores[0], median_score=scores[len(scores) // 2],
            both_lower=sum(rows[n]["complete"] and rows[n]["truck"] < 0 and rows[n]["vessel"] < 0 for n in NAMES),
            unfinished=[n for n in NAMES if not rows[n]["complete"]], updated=bool(finished), candidates=rows,
            gradient_norm=float(grad.norm()), step_norm=float(step.norm()),
            checkpoint_sha256=file_sha256(checkpoint_path(g + 1))))
        c = rows["center"]
        note(f"generation {g}: center truck {100 * (c['truck'] or 0):+.2f}% vessel {100 * (c['vessel'] or 0):+.2f}%, "
             f"best score {100 * scores[0]:+.2f}%, step {float(step.norm()):.3f}")
    note("training done")


# ---------------------------------------------------------------- month ledgers
def exit_travel(manifest):
    with gzip.open(manifest, "rt", encoding="utf8") as stream:
        return {e["job_id"]: float(e.get("exit_travel_s") or 0.) for e in json.load(stream)["schedule"]}


def ledger(folder, travel):
    trucks = [json.loads(x) for x in gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8")]
    ships = json.loads((folder / "ships.json").read_text(encoding="utf8"))
    days = {}
    for r in trucks:
        d = days.setdefault(str(r["day"]), dict(trucks=0, truck_min=0., turn_min=0., ships=0, ship_min=0.))
        d["trucks"] += 1
        d["truck_min"] += r["seconds"] / 60
        d["turn_min"] += (r["seconds"] + travel[r["job"]]) / 60
    for s in ships:
        d = days.setdefault(str(s["day"]), dict(trucks=0, truck_min=0., turn_min=0., ships=0, ship_min=0.))
        d["ships"] += 1
        d["ship_min"] += s["seconds"] / 60
    truck = math.fsum(r["seconds"] for r in trucks) / 60
    turn = math.fsum(r["seconds"] + travel[r["job"]] for r in trucks) / 60
    ship = math.fsum(s["seconds"] for s in ships) / 60
    return dict(trucks=len(trucks), ships=len(ships), unfinished_trucks=sum(r["finish"] is None for r in trucks),
                unfinished_ships=sum(s["finish"] is None for s in ships), truck_minutes=truck, turn_minutes=turn,
                ship_minutes=ship, weighted=truck + pls.VESSEL_WEIGHT * ship, turn_min_per_truck=turn / len(trucks),
                truck_min_per_truck=truck / len(trucks), ship_h_per_ship=ship / len(ships) / 60,
                days=dict(sorted(days.items(), key=lambda kv: int(kv[0]))))


def compare(a, b):
    """Arm a against arm b on one month: averages, window days and the split by daily load (report only)."""
    if a.get("stopped") or b.get("stopped"):
        return None
    lower, ratios, loads = 0, [], {}
    for d in WINDOW:
        x, y = a["days"].get(str(d)), b["days"].get(str(d))
        if not (x and y and x["trucks"] and y["trucks"]):
            continue
        ratio = (x["turn_min"] / x["trucks"]) / (y["turn_min"] / y["trucks"])
        ratios.append(ratio)
        lower += ratio < 1
        row = loads.setdefault(str(a["loads"][d]), dict(days=0, days_lower=0, trucks=0, turn_a=0., turn_b=0., ships=0,
                                                        ship_a=0., ship_b=0.))
        row["days"] += 1
        row["days_lower"] += ratio < 1
        row["trucks"] += x["trucks"]
        row["turn_a"] += x["turn_min"]
        row["turn_b"] += y["turn_min"]
        row["ships"] += x["ships"]
        row["ship_a"] += x["ship_min"]
        row["ship_b"] += y["ship_min"]
    by_load = {k: dict(days=r["days"], days_lower=r["days_lower"], ships=r["ships"],
                       turn_min_per_truck=[r["turn_b"] / r["trucks"], r["turn_a"] / r["trucks"]],
                       ship_h_change=(r["ship_a"] - r["ship_b"]) / r["ships"] / 60 if r["ships"] else None)
               for k, r in sorted(loads.items(), key=lambda kv: int(kv[0]))}
    return dict(turn_min_per_truck=a["turn_min_per_truck"] - b["turn_min_per_truck"],
                ship_h_per_ship=a["ship_h_per_ship"] - b["ship_h_per_ship"],
                truck_relative=a["turn_min_per_truck"] / b["turn_min_per_truck"] - 1,
                ship_relative=a["ship_h_per_ship"] / b["ship_h_per_ship"] - 1,
                weighted_relative=(a["weighted"] - b["weighted"]) / b["weighted"],
                window_days=len(ratios), days_lower=lower, max_daily_ratio=max(ratios), by_load=by_load)


def both(a, b):
    """Pre-registered verdict of arm a against the rule b: both averages lower, all work finished, never stopped."""
    if a.get("stopped") or not a["complete"]:
        return "failed guard"
    lower = (a["turn_min_per_truck"] < b["turn_min_per_truck"], a["ship_h_per_ship"] < b["ship_h_per_ship"])
    higher = (a["turn_min_per_truck"] > b["turn_min_per_truck"], a["ship_h_per_ship"] > b["ship_h_per_ship"])
    return "both better" if all(lower) else "both worse" if all(higher) else "mixed"


# ---------------------------------------------------------------- development month
def test_month():
    cfg = setting(False)
    info = read(cfg["test"])
    travel = exit_travel(Path(cfg["manifests"]) / info["path"])
    loads = [d["load"] for d in info["days"]]
    folder = ROOT / "test" / "joint"
    model = checkpoint_path(GENERATIONS)
    started = time.monotonic()
    result, stopped = replay(rule_limit(est.ROOT / "test" / "rule" / "progress.json"), "trained", info_path=cfg["test"],
                             manifest_dir=cfg["manifests"], checkpoint=model, folder=folder, stochastic=False,
                             horizon=cfg["horizon"], resolver_factory=NoWaitPromotionResolver, inference_device="cpu")
    record = dict(name="joint", seconds=time.monotonic() - started, model_sha256=file_sha256(model),
                  stopped=stopped or None, complete=bool(result and result["complete"]), loads=loads)
    if not stopped:
        record.update(ledger(folder, travel))
    save(OUT / "evaluation" / "joint.json", record)
    for name in ("rule", "es"):                      # YR-332-cj's ledgers: same frozen code and input
        source = est.read(est.OUT / "evaluation" / f"{name}.json")
        save(OUT / "evaluation" / f"{name}.json", dict(name=name, source=f"YR-332-cj ledger '{name}'", stopped=None,
                                                       complete=source["complete"], loads=loads,
                                                       **ledger(est.ROOT / "test" / name, travel)))


def development():
    paths = {n: OUT / "evaluation" / f"{n}.json" for n in ARMS}
    if not all(p.exists() for p in paths.values()):
        return None
    arms = {n: read(p) for n, p in paths.items()}
    verdict = both(arms["joint"], arms["rule"])
    return dict(verdict="pass" if verdict == "both better" else "fail", joint_vs_rule_verdict=verdict,
                averages={n: {k: a.get(k) for k in ("turn_min_per_truck", "ship_h_per_ship", "weighted", "complete", "stopped")}
                          for n, a in arms.items()},
                joint_vs_rule=compare(arms["joint"], arms["rule"]), joint_vs_es=compare(arms["joint"], arms["es"]),
                es_vs_rule=compare(arms["es"], arms["rule"]))


# ---------------------------------------------------------------- reserved final months
def final_build(month):
    folder = ROOT / "final" / str(month)
    if (folder / "input.json").exists():
        return
    reserved = read(OUT / "seeds.json")["months"]["reserved"]
    if month not in reserved:
        raise ValueError(f"{month} is not a reserved month")
    days = plan_month(month)
    own = {d.seed for d in days}
    for other in list(USED_MONTHS.values()) + [m for m in reserved if m != month]:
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
    save(folder / "input.json", dict(split="final", seed=month, days=[d.as_dict() for d in days],
                                     orders=sum(d.load for d in days), independent_builds=2, **first))


def final_run(month, arm):
    folder = ROOT / "final" / str(month)
    info = read(folder / "input.json")
    travel = exit_travel(folder / info["path"])
    runs = ROOT / "final-runs" / f"{month}-{arm}"
    started = time.monotonic()
    model = None if arm == "rule" else START if arm == "es" else checkpoint_path(GENERATIONS)
    if arm == "es" and file_sha256(model) != START_SHA:
        raise ValueError("The YR-332-cj policy changed")
    if arm == "rule":
        result, stopped = replay(None, "SPT_UNGUARDED", info_path=folder / "input.json", manifest_dir=folder, folder=runs)
    else:
        result, stopped = replay(rule_limit(ROOT / "final-runs" / f"{month}-rule" / "progress.json"), "trained",
                                 info_path=folder / "input.json", manifest_dir=folder, checkpoint=model, folder=runs,
                                 stochastic=False, horizon=len(info["days"]) * DAY_S,
                                 resolver_factory=NoWaitPromotionResolver, inference_device="cpu")
    record = dict(month=month, arm=arm, seconds=time.monotonic() - started, input_sha256=info["sha256"],
                  model_sha256=None if model is None else file_sha256(model), stopped=stopped or None,
                  complete=bool(result and result["complete"]), loads=[d["load"] for d in info["days"]])
    if not stopped:
        record.update(ledger(runs, travel))
    save(OUT / "final" / f"{month}-{arm}.json", record)


def final(workers):
    dev = development()
    if not dev or dev["verdict"] != "pass":
        raise RuntimeError("The reserved months are used only after a passed development month")
    months = read(OUT / "seeds.json")["months"]["reserved"]
    stages = [[(f"build {m}", ["final-build", str(m)], ROOT / "logs" / f"final-build-{m}.log", ROOT / "final" / str(m) / "input.json")
               for m in months],
              [(f"{m}/rule", ["final-run", str(m), "rule"], ROOT / "logs" / f"final-{m}-rule.log", OUT / "final" / f"{m}-rule.json")
               for m in months],
              [(f"{m}/{a}", ["final-run", str(m), a], ROOT / "logs" / f"final-{m}-{a}.log", OUT / "final" / f"{m}-{a}.json")
               for m in months for a in ("es", "joint")]]
    for stage in stages:
        failed = pool([c[:3] for c in stage if not c[3].exists()], workers)
        if failed:
            raise RuntimeError(f"Final runs failed: {failed}")


def final_summary():
    months = read(OUT / "seeds.json")["months"]["reserved"]
    paths = {(m, a): OUT / "final" / f"{m}-{a}.json" for m in months for a in ARMS}
    if not all(p.exists() for p in paths.values()):
        return None
    out = {}
    for m in months:
        arms = {a: read(paths[(m, a)]) for a in ARMS}
        out[str(m)] = dict(
            verdict=both(arms["joint"], arms["rule"]), rule_finished=arms["rule"]["complete"],
            averages={a: {k: r.get(k) for k in ("turn_min_per_truck", "ship_h_per_ship", "weighted", "complete", "stopped")}
                      for a, r in arms.items()},
            joint_vs_rule=compare(arms["joint"], arms["rule"]), es_vs_rule=compare(arms["es"], arms["rule"]),
            joint_vs_es=compare(arms["joint"], arms["es"]))
    verdicts = [v["verdict"] for v in out.values()]
    final_verdict = ("confirmed" if verdicts.count("both better") == 3
                     else "partly confirmed" if verdicts.count("both better") == 2
                     and not {"both worse", "failed guard"} & set(verdicts) else "not confirmed")
    return dict(months=out, verdicts=verdicts, final=final_verdict)


# ---------------------------------------------------------------- summary
def summarize():
    report = {}
    if (OUT / "inputs.json").exists():
        plan = read(OUT / "inputs.json")
        report["generations"] = [{k: v for k, v in read(p).items() if k not in ("candidates", "inputs")}
                                 for p in sorted((OUT / "generations").glob("g*.json"))]
        report["validation"] = {str(g): changes(plan["validation"], f"final-{g:02d}") for g in VALIDATE_AT
                                if all((OUT / "runs" / f"{s}-final-{g:02d}.json").exists() for s in plan["validation"])}
    report["development_month"] = development()
    report["final"] = final_summary() if (OUT / "seeds.json").exists() else None
    save(OUT / "summary.json", report)
    for x in report.get("generations", []):
        c = x["center"]
        print(f"g{x['generation']:02d}: center truck {100 * (c['truck'] or 0):+.2f}% vessel {100 * (c['vessel'] or 0):+.2f}% "
              f"| best {100 * x['best_score']:+.2f}% | both lower {x['both_lower']}/32 | unfinished {len(x['unfinished'])}")
    for g, v in report.get("validation", {}).items():
        print(f"validation {g}: truck {100 * (v['truck'] or 0):+.2f}% vessel {100 * (v['vessel'] or 0):+.2f}% complete {v['complete']}")
    if report["development_month"]:
        print("development month:", json.dumps(report["development_month"]["averages"]), report["development_month"]["verdict"])
    if report["final"]:
        print("final:", report["final"]["verdicts"], report["final"]["final"])


def diagnose():
    """Post-hoc (after the development month): which side set each candidate's score and what the ranking favoured."""
    rows = []
    for path in sorted((OUT / "generations").glob("g*.json")):
        r = read(path)
        ranked = sorted([r["candidates"][n] for n in NAMES if r["candidates"][n]["complete"]],
                        key=lambda v: (v["score"], v["weighted"]))

        def mean(rows_, key):
            return sum(x[key] for x in rows_) / len(rows_)
        rows.append(dict(generation=r["generation"], heavy_day=max(max(v) for v in r["loads"].values()) >= 12500,
                         candidates=len(ranked), vessel_decided=sum(v["vessel"] >= v["truck"] for v in ranked),
                         center=dict(truck=r["center"]["truck"], vessel=r["center"]["vessel"]),
                         top8=dict(truck=mean(ranked[:8], "truck"), vessel=mean(ranked[:8], "vessel")),
                         bottom8=dict(truck=mean(ranked[-8:], "truck"), vessel=mean(ranked[-8:], "vessel"))))
    save(OUT / "rank-diagnosis.json", dict(
        note="post-hoc reading of the stored generation records, after the development month; not a pre-registered test",
        candidates=sum(x["candidates"] for x in rows), vessel_decided=sum(x["vessel_decided"] for x in rows),
        top8_truck_less_negative=sum(x["top8"]["truck"] > x["bottom8"]["truck"] for x in rows), generations=rows))
    note("rank diagnosis written")


def run_all(workers):
    inputs(workers)
    train(workers)
    if not (OUT / "evaluation" / "joint.json").exists():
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
    parser.add_argument("command", choices=["seeds", "inputs", "build", "run", "train", "test", "final", "final-build",
                                            "final-run", "all", "summarize", "diagnose"])
    parser.add_argument("a", nargs="?")
    parser.add_argument("b", nargs="?")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.command in ("build", "run", "test", "final-build", "final-run"):
        torch.set_num_threads(1)
    if args.command == "seeds":
        seeds()
    elif args.command == "inputs":
        inputs(args.workers)
    elif args.command == "build":
        build_input(int(args.a))
    elif args.command == "run":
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
    elif args.command == "diagnose":
        diagnose()
    else:
        summarize()
