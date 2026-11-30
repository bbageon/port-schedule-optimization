"""YR-332-cj: evolution strategies on the whole crane policy (compare whole policies on the same days).

Start: YR-332-ch's network that imitates the classic shortest-job rule (no 24-minute promotion). Each generation draws
16 Gaussian directions over the policy parameters (embedding, attention blocks, actor head; not the critic), runs
theta +- sigma x direction and the current theta on the same three new three-day inputs, ranks the 32 costs and moves
theta with Adam along the rank-weighted directions (OpenAI evolution strategies). The rule's cost on every input is
recorded as a reference. Training inputs pass a screen first: the rule must finish all work on them.

Run with the frozen copy ../yr332-flat-fa00b1f9 as the working directory.

  inputs [--workers N]        build the candidate inputs and screen them with the rule
  run <seed> <policy>         one run: 'rule', 'g<g>-center', 'g<g>-d<i>-<p|m>' or 'final-<g>' (theta_g, no noise)
  train [--workers N]         the generations (resumable), with the scheduled validation runs
  evaluate                    the test month: final policy, start network and the rule, side by side
  summarize                   training curve and the test-month judgement
"""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_level_search as pls  # noqa: E402  (puts the frozen copy first on sys.path; shared costs and settings)
import torch  # noqa: E402
import month_crane_replay  # noqa: E402
from joint_turnaround_train import setting  # noqa: E402
from month_crane_input import build  # noqa: E402
from value_stability import restore  # noqa: E402
from yard_rl.v7.crane.no_wait_promotion import NoWaitPromotionResolver  # noqa: E402
from yard_rl.v7.ppo.continuous import make_plan  # noqa: E402
from yard_rl.v7.stage.month import DAY_S  # noqa: E402
from yard_rl.v7.stage.seed_bundle import file_sha256  # noqa: E402

FROZEN = pls.FROZEN
REPO = pls.REPO
OUT = REPO / "outputs/reports/yr332_es_training"
ROOT = REPO / "build/yr332_joint_turnaround/es-training"
START = pls.MODEL                                   # YR-332-ch's rule-imitation network
START_SHA = "acf6f3088da8fa8758a81a1d4dbab732b25147c2cefbb9af054d31b3a8580a27"
LOAD = 7500
GENERATIONS, PAIRS, PER_GENERATION, VALIDATION = 16, 16, 3, 2
SIGMA, LEARNING_RATE, BETAS = 0.0320, 0.01, (0.9, 0.999)
NOISE_SEED = 33209000
VALIDATE_AT = (0, 4, 8, 12, 16)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def note(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


# ---------------------------------------------------------------- policy parameters as one vector
def policy_params(net):
    return [p for name, p in net.named_parameters() if name.split(".")[0] in pls.POLICY_PARTS]


def get_vector(net):
    return torch.cat([p.detach().reshape(-1).cpu() for p in policy_params(net)])


def set_vector(net, vector):
    i = 0
    with torch.no_grad():
        for p in policy_params(net):
            n = p.numel()
            p.copy_(vector[i:i + n].reshape(p.shape).to(p.device))
            i += n


def direction(g, i, size):
    return torch.randn(size, generator=torch.Generator().manual_seed(NOISE_SEED + 1000 * g + i))


def checkpoint_path(g):
    return ROOT / "models" / f"theta-{g:02d}.pt"


def write_checkpoint(path, vector, template=START):
    obj = torch.load(template, map_location="cpu", weights_only=False)
    net = restore(template)[0]
    set_vector(net, vector)
    obj["state_dict"] = {k: v.cpu() for k, v in net.state_dict().items()}
    obj["arm"] = "evolution_strategies"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


# ---------------------------------------------------------------- inputs
def build_input(seed):
    base = ROOT / "inputs" / str(seed)
    if (base / "input.json").exists():
        return
    base.mkdir(parents=True, exist_ok=True)
    days = make_plan(seed, 3, LOAD)
    with TemporaryDirectory(dir=base) as tmp:
        path = Path(tmp) / "input.json.gz"
        stamp = build(seed, days, path)
        path.replace(base / "input.json.gz")
    save(base / "input.json", dict(**stamp, seed=seed, days=[d.as_dict() for d in days]))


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
                print(time.strftime("%H:%M:%S"), f"{name} exit {proc.returncode}", flush=True)
    return failed


def inputs(workers):
    seeds = read(OUT / "seeds.json")["candidates"]
    failed = pool([(f"build {s}", ["build", str(s)], ROOT / "logs" / f"build-{s}.log") for s in seeds
                   if not (ROOT / "inputs" / str(s) / "input.json").exists()], workers)
    if failed:
        raise RuntimeError(f"Input builds failed: {failed}")
    failed = pool([(f"{s}/rule", ["run", str(s), "rule"], ROOT / "logs" / f"{s}-rule.log") for s in seeds
                   if not (OUT / "runs" / f"{s}-rule.json").exists()], workers)
    if failed:
        raise RuntimeError(f"Screen runs failed: {failed}")
    passed = [s for s in seeds if read(OUT / "runs" / f"{s}-rule.json")["complete"]]
    need = GENERATIONS * PER_GENERATION + VALIDATION
    if len(passed) < need:
        raise RuntimeError(f"Only {len(passed)} inputs passed the screen; {need} needed")
    save(OUT / "inputs.json", dict(
        screened=len(seeds), passed=len(passed), rule_unfinished=[s for s in seeds if s not in passed],
        training=[passed[PER_GENERATION * g:PER_GENERATION * (g + 1)] for g in range(GENERATIONS)],
        validation=passed[GENERATIONS * PER_GENERATION:need]))
    note(f"inputs: {len(passed)} of {len(seeds)} passed the rule screen")


# ---------------------------------------------------------------- one run
def run_policy(seed, policy):
    base = ROOT / "inputs" / str(seed)
    folder = ROOT / "runs" / f"{seed}-{policy}"
    started = time.monotonic()
    if policy == "rule":
        result = month_crane_replay.run("SPT_UNGUARDED", False, info_path=base / "input.json", manifest_dir=base,
                                        folder=folder)
        model = None
    else:
        parts = policy.split("-")
        g = int(parts[1]) if parts[0] == "final" else int(parts[0][1:])
        model = checkpoint_path(g)
        move = None
        if parts[0] != "final" and parts[1] != "center":
            i, sign = int(parts[1][1:]), (1. if parts[2] == "p" else -1.)
            move = (g, i, sign)

        def factory(net, **kwargs):
            if move is not None:
                theta = get_vector(net)
                set_vector(net, theta + move[2] * SIGMA * direction(move[0], move[1], theta.numel()))
            return NoWaitPromotionResolver(net, **kwargs)
        result = month_crane_replay.run("trained", False, info_path=base / "input.json", manifest_dir=base,
                                        checkpoint=model, folder=folder, stochastic=False, horizon=pls.HORIZON,
                                        resolver_factory=factory, inference_device="cpu")
    trucks = [json.loads(x) for x in gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8")]
    ships = json.loads((folder / "ships.json").read_text(encoding="utf8"))
    save(OUT / "runs" / f"{seed}-{policy}.json", dict(
        seed=seed, policy=policy, seconds=time.monotonic() - started, complete=bool(result["complete"]),
        unfinished_trucks=sum(r["finish"] is None for r in trucks), unfinished_ships=sum(s["finish"] is None for s in ships),
        model_sha256=None if model is None else file_sha256(model), **pls.costs(folder)))


# ---------------------------------------------------------------- training
def centered_ranks(costs):
    """Lowest cost +0.5 ... highest cost -0.5 (ties share the mean rank)."""
    order = sorted(range(len(costs)), key=costs.__getitem__)
    rank = [0.] * len(costs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and costs[order[j + 1]] == costs[order[i]]:
            j += 1
        for m in range(i, j + 1):
            rank[order[m]] = (i + j) / 2
        i = j + 1
    n = len(costs) - 1
    return [0.5 - r / n for r in rank]


def train(workers):
    plan = read(OUT / "inputs.json")
    if file_sha256(START) != START_SHA:
        raise ValueError("The start network changed")
    if not checkpoint_path(0).exists():
        write_checkpoint(checkpoint_path(0), get_vector(restore(START)[0]))
    state_path = ROOT / "models" / "adam.pt"
    for g in range(GENERATIONS + 1):
        if g == GENERATIONS or not (OUT / "generations" / f"g{g:02d}.json").exists():
            commands = []
            if g in VALIDATE_AT:
                commands += [(f"{s}/final-{g:02d}", ["run", str(s), f"final-{g:02d}"], ROOT / "logs" / f"{s}-final-{g:02d}.log")
                             for s in plan["validation"]]
            if g < GENERATIONS:
                for s in plan["training"][g]:
                    names = [f"g{g:02d}-center"] + [f"g{g:02d}-d{i:02d}-{x}" for i in range(PAIRS) for x in "pm"]
                    commands += [(f"{s}/{n}", ["run", str(s), n], ROOT / "logs" / f"{s}-{n}.log") for n in names]
            commands = [c for c in commands if not (OUT / "runs" / f"{c[0].replace('/', '-')}.json").exists()]
            note(f"generation {g}: {len(commands)} runs pending")
            failed = pool(commands, workers)
            if failed:
                raise RuntimeError(f"Runs failed in generation {g}: {failed}")
        if g == GENERATIONS:
            break
        if (OUT / "generations" / f"g{g:02d}.json").exists():
            continue
        seeds = plan["training"][g]
        cost = {n: sum(read(OUT / "runs" / f"{s}-g{g:02d}-{n}.json")["weighted"] for s in seeds)
                for n in ["center"] + [f"d{i:02d}-{x}" for i in range(PAIRS) for x in "pm"]}
        names = [f"d{i:02d}-{x}" for i in range(PAIRS) for x in "pm"]
        utility = dict(zip(names, centered_ranks([cost[n] for n in names])))
        theta = get_vector(restore(checkpoint_path(g))[0])
        grad = torch.zeros_like(theta)
        for i in range(PAIRS):
            grad += (utility[f"d{i:02d}-p"] - utility[f"d{i:02d}-m"]) * direction(g, i, theta.numel())
        grad /= PAIRS * SIGMA
        state = torch.load(state_path) if g > 0 else dict(m=torch.zeros_like(theta), v=torch.zeros_like(theta), t=0)
        state["t"] += 1
        state["m"] = BETAS[0] * state["m"] + (1 - BETAS[0]) * grad
        state["v"] = BETAS[1] * state["v"] + (1 - BETAS[1]) * grad ** 2
        m_hat = state["m"] / (1 - BETAS[0] ** state["t"])
        v_hat = state["v"] / (1 - BETAS[1] ** state["t"])
        step = LEARNING_RATE * m_hat / (v_hat.sqrt() + 1e-8)          # ascent on the rank utility
        write_checkpoint(checkpoint_path(g + 1), theta + step)
        torch.save(state, state_path)
        rule = sum(read(OUT / "runs" / f"{s}-rule.json")["weighted"] for s in seeds)
        population = sorted(cost[n] for n in names)
        save(OUT / "generations" / f"g{g:02d}.json", dict(
            generation=g, inputs=seeds, center=cost["center"], rule=rule,
            center_vs_rule=(cost["center"] - rule) / rule, best=population[0], median=population[len(population) // 2],
            unfinished=[n for n in names if any(not read(OUT / "runs" / f"{s}-g{g:02d}-{n}.json")["complete"] for s in seeds)],
            gradient_norm=float(grad.norm()), step_norm=float(step.norm()),
            checkpoint_sha256=file_sha256(checkpoint_path(g + 1))))
        note(f"generation {g}: center vs rule {100 * (cost['center'] - rule) / rule:+.2f}%, step {float(step.norm()):.3f}")
    note("training done")


# ---------------------------------------------------------------- test month
def evaluate():
    cfg = setting(False)
    jobs = {"es": checkpoint_path(GENERATIONS), "start": START, "rule": None}
    procs = {}
    for name, model in jobs.items():
        if (OUT / "evaluation" / f"{name}.json").exists():
            continue
        log = (ROOT / "logs" / f"test-{name}.log").open("w", encoding="utf8")
        procs[name] = (subprocess.Popen([sys.executable, "-X", "utf8", __file__, "test", name], cwd=FROZEN,
                                        stdout=log, stderr=subprocess.STDOUT), log)
    for name, (proc, log) in procs.items():
        if proc.wait():
            raise RuntimeError(f"Test month run {name} failed")
        log.close()
    note("evaluation done")


def test_month(name):
    cfg = setting(False)
    folder = ROOT / "test" / name
    started = time.monotonic()
    if name == "rule":
        result = month_crane_replay.run("SPT_UNGUARDED", False, info_path=cfg["test"], manifest_dir=cfg["manifests"],
                                        folder=folder)
    else:
        model = checkpoint_path(GENERATIONS) if name == "es" else START
        result = month_crane_replay.run("trained", False, info_path=cfg["test"], manifest_dir=cfg["manifests"],
                                        checkpoint=model, folder=folder, stochastic=False, horizon=cfg["horizon"],
                                        resolver_factory=NoWaitPromotionResolver, inference_device="cpu")
    trucks = [json.loads(x) for x in gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8")]
    ships = json.loads((folder / "ships.json").read_text(encoding="utf8"))
    days = {}
    for r in trucks:
        d = days.setdefault(r["day"], dict(truck=0., trucks=0, ship=0.))
        d["truck"] += r["seconds"] / 60
        d["trucks"] += 1
    for s in ships:
        days.setdefault(s["day"], dict(truck=0., trucks=0, ship=0.))["ship"] += s["seconds"] / 60
    save(OUT / "evaluation" / f"{name}.json", dict(name=name, seconds=time.monotonic() - started,
                                                    complete=bool(result["complete"]), **pls.costs(folder),
                                                    days={str(k): v for k, v in sorted(days.items())}))


def summarize():
    generations = [read(p) for p in sorted((OUT / "generations").glob("g*.json"))]
    plan = read(OUT / "inputs.json")
    validation = {}
    for g in VALIDATE_AT:
        rows = [OUT / "runs" / f"{s}-final-{g:02d}.json" for s in plan["validation"]]
        if all(r.exists() for r in rows):
            policy = sum(read(r)["weighted"] for r in rows)
            rule = sum(read(OUT / "runs" / f"{s}-rule.json")["weighted"] for s in plan["validation"])
            validation[str(g)] = dict(policy=policy, rule=rule, vs_rule=(policy - rule) / rule)
    report = dict(generations=[{k: v for k, v in x.items() if k != "inputs"} for x in generations], validation=validation)
    tests = {n: read(OUT / "evaluation" / f"{n}.json") for n in ("es", "start", "rule") if (OUT / "evaluation" / f"{n}.json").exists()}
    if len(tests) == 3:
        def compare(a, b):
            da, db = tests[a]["days"], tests[b]["days"]
            daily = [(da[d]["truck"] + pls.VESSEL_WEIGHT * da[d]["ship"]) - (db[d]["truck"] + pls.VESSEL_WEIGHT * db[d]["ship"])
                     for d in da if d in db and int(d) < 30]
            month = tests[a]["weighted"] - tests[b]["weighted"]
            lower, higher = sum(x < 0 for x in daily), sum(x > 0 for x in daily)
            verdict = ("better" if month < 0 and lower >= 20 else "worse" if month > 0 and higher >= 20 else "similar")
            return dict(month_relative=month / tests[b]["weighted"], days_lower=lower, days_higher=higher, verdict=verdict,
                        truck_min_per_truck=(tests[a]["truck_minutes"] - tests[b]["truck_minutes"]) / tests[b]["trucks"],
                        ship_h_per_ship=(tests[a]["ship_minutes"] - tests[b]["ship_minutes"]) / tests[b]["ships"] / 60)
        report["test_month"] = dict(
            costs={n: {k: v for k, v in t.items() if k != "days"} for n, t in tests.items()},
            es_vs_rule=compare("es", "rule"), es_vs_start=compare("es", "start"), start_vs_rule=compare("start", "rule"))
    save(OUT / "summary.json", report)
    for x in generations:
        print(f"g{x['generation']:02d}: center vs rule {100 * x['center_vs_rule']:+.2f}%, unfinished {len(x['unfinished'])}, "
              f"step {x['step_norm']:.3f}")
    print("validation:", {g: f"{100 * v['vs_rule']:+.2f}%" for g, v in validation.items()})
    if "test_month" in report:
        print("test month:", json.dumps({k: v for k, v in report["test_month"].items() if k != "costs"}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["inputs", "build", "run", "train", "evaluate", "test", "summarize"])
    parser.add_argument("a", nargs="?")
    parser.add_argument("b", nargs="?")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.command in ("run", "test", "build"):
        torch.set_num_threads(1)
    if args.command == "inputs":
        inputs(args.workers)
    elif args.command == "build":
        build_input(int(args.a))
    elif args.command == "run":
        run_policy(int(args.a), args.b)
    elif args.command == "train":
        train(args.workers)
    elif args.command == "evaluate":
        evaluate()
    elif args.command == "test":
        test_month(args.a)
    else:
        summarize()
