"""YR-332-ch stage 1: does comparing whole policies on the same days carry a learning signal? (measurement only)

A start network imitates the classic shortest-job rule (no 24-minute promotion). Its policy parameters (embedding,
attention blocks, actor head; not the critic) are moved along random directions, + and - the same direction, and
every moved policy runs the same three-day inputs to the end with greedy choices. If the final-cost difference
between + and - of one direction repeats across inputs, whole-policy comparison carries a signal an
evolution-strategies update could follow. No policy is trained by these runs.

Run with the frozen copy ../yr332-flat-fa00b1f9 as the working directory (as YR-332-cb/bz/cd); outputs go to this
repository.

  scenarios                 the four three-day inputs (7,500 trucks a day, new diagnostic seeds)
  imitate                   start model -> imitation of the rule on stored decisions (GPU); held-out agreement
  calibrate                 perturbation sizes that change about 5% and 20% of greedy choices on held-out decisions
  run <seed> <policy>       one run; policy 'rule', 'base' or 'l<level>-d<direction>-<p|m>'
  all [--workers N]         every pending run, then the summary
  summarize                 reproducibility of the direction effects across inputs
"""
import argparse
from collections import defaultdict
import gzip
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

FROZEN = Path.cwd()
sys.path[:0] = [str(FROZEN / "scripts/v7"), str(FROZEN / "src")]
os.environ.setdefault("YARD_TRAIN_DEVICE", "cuda")
os.environ.setdefault("YARD_INFERENCE_DEVICE", "cpu")

import torch  # noqa: E402
import short_window_train as swt  # noqa: E402
swt.configure_gate_age("flat")
import month_crane_replay  # noqa: E402
from crane_devices import device_for  # noqa: E402
from joint_turnaround_train import MODEL_SEED, START  # noqa: E402
from month_crane_input import build  # noqa: E402
from value_stability import restore  # noqa: E402
from yard_rl.v7.crane.actor_critic import pack_states  # noqa: E402
from yard_rl.v7.crane.no_wait_promotion import NoWaitPromotionResolver  # noqa: E402
from yard_rl.v7.ppo.continuous import make_plan  # noqa: E402
from yard_rl.v7.stage.month import DAY_S  # noqa: E402
from yard_rl.v7.stage.seed_bundle import file_sha256  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/reports/yr332_policy_level_search"
ROOT = REPO / "build/yr332_joint_turnaround/policy-search"
MODEL = ROOT / "models" / "imitation.pt"
LOAD, SEEDS = 7500, (9980301, 9984302, 9988303, 9992304)
DUR = 5                                   # planned duration feature (hours, saturated at 1)
TRAIN_TAGS, VALID_TAG = [f"wave-0-{k}" for k in range(4)], "wave-3-0"
POLICY_PARTS = ("embedding", "blocks", "actor")
LEVELS, DIRECTIONS = (0.05, 0.20), 16      # target shares of changed greedy choices; directions per level
NOISE_SEED = 33208300
VESSEL_WEIGHT = 67.
HORIZON = 30 * DAY_S                      # the start model's clock scale, as in the paired dispatch replays
BOOT = 2000


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


# ---------------------------------------------------------------- inputs
def scenarios():
    for seed in SEEDS:
        base = ROOT / "inputs" / str(seed)
        if (base / "input.json").exists():
            continue
        base.mkdir(parents=True, exist_ok=True)
        days = make_plan(seed, 3, LOAD)
        with TemporaryDirectory(dir=base) as tmp:
            path = Path(tmp) / "input.json.gz"
            stamp = build(seed, days, path)
            path.replace(base / "input.json.gz")
        save(base / "input.json", dict(**stamp, seed=seed, days=[d.as_dict() for d in days]))
        print("input", seed, flush=True)


# ---------------------------------------------------------------- imitation of the rule
def rule_steps(samples):
    """(sample, legal options, the rule's choice) for every choice step with two or more options."""
    rows = []
    for n, s in enumerate(samples):
        feats = s.state.features
        for legal in s.masks:
            if len(legal) >= 2:
                rows.append((n, list(legal), min(legal, key=lambda i: (float(feats[i][DUR]), i))))
    return rows


def greedy(net, samples, rows):
    """The network's greedy choice for every row."""
    by_sample = defaultdict(list)
    for r, (n, legal, _) in enumerate(rows):
        by_sample[n].append((r, legal))
    picks = [None] * len(rows)
    order = sorted(by_sample)
    with torch.no_grad():
        for b in range(0, len(order), 256):
            ids = order[b:b + 256]
            logits = net(pack_states([samples[n].state for n in ids]))[0].float().cpu()
            for p, n in enumerate(ids):
                for r, legal in by_sample[n]:
                    picks[r] = legal[int(logits[p][legal].argmax())]
    return picks


def agreement(net, samples, rows):
    picks = greedy(net.eval(), samples, rows)
    return sum(p == t for p, (_, _, t) in zip(picks, rows)) / len(rows)


def imitate(epochs=6):
    device = device_for("train")
    torch.manual_seed(NOISE_SEED)
    train = [s for tag in TRAIN_TAGS for s in swt.load(tag)]
    valid = swt.load(VALID_TAG)[:20000]
    rows, vrows = rule_steps(train), rule_steps(valid)
    by_sample = defaultdict(list)
    for n, legal, target in rows:
        by_sample[n].append((legal, target))
    net, _, _ = restore(START, device=device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    history = [dict(epoch=0, validation_agreement=agreement(net, valid, vrows))]
    print(history[-1], flush=True)
    rng = random.Random(NOISE_SEED + 1)
    ids = sorted(by_sample)
    for epoch in range(1, epochs + 1):
        net.train()
        rng.shuffle(ids)
        total = count = 0.
        for b in range(0, len(ids), 256):
            batch = ids[b:b + 256]
            logits = net(pack_states([train[n].state for n in batch]))[0]
            position, legal_rows, targets = [], [], []
            for p, n in enumerate(batch):
                for legal, target in by_sample[n]:
                    position.append(p)
                    legal_rows.append(legal)
                    targets.append(target)
            chosen = logits[torch.tensor(position, device=logits.device)]
            mask = torch.full(tuple(chosen.shape), -torch.inf)
            for r, legal in enumerate(legal_rows):
                mask[r, legal] = 0.
            mask = mask.to(logits.device)
            loss = torch.nn.functional.cross_entropy(chosen + mask, torch.tensor(targets, device=logits.device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss) * len(targets)
            count += len(targets)
        history.append(dict(epoch=epoch, train_loss=total / count, validation_agreement=agreement(net, valid, vrows)))
        print(history[-1], flush=True)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model_config=net.config, state_dict={k: v.cpu() for k, v in net.state_dict().items()},
                    optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(), arm="rule_imitation",
                    seed=MODEL_SEED, source=str(START)), MODEL)
    save(OUT / "imitation.json", dict(start=str(START), train=TRAIN_TAGS, validation=f"{VALID_TAG} first 20,000",
                                      train_steps=len(rows), validation_steps=len(vrows), optimizer="Adam lr 0.001, batch 256",
                                      history=history, model_sha256=file_sha256(MODEL)))


# ---------------------------------------------------------------- perturbations
def perturb(net, sigma, direction, sign):
    """Add sign x sigma x the direction's Gaussian noise to every policy parameter (same noise for + and -)."""
    g = torch.Generator().manual_seed(NOISE_SEED + 1000 + direction)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if name.split(".")[0] in POLICY_PARTS:
                p.add_(sign * sigma * torch.randn(p.shape, generator=g).to(p.device))


def calibrate():
    device = device_for("train")
    valid = swt.load(VALID_TAG)[:20000]
    rows = rule_steps(valid)
    base_net = restore(MODEL, device=device)[0].eval()
    base = greedy(base_net, valid, rows)
    grid = [10 ** (e / 4) for e in range(-16, 1, 2)]  # 1e-4 .. 1, half decades
    curve = []
    for sigma in grid:
        shares = []
        for d in range(4):                              # calibration directions, not used later
            net = restore(MODEL, device=device)[0].eval()
            perturb(net, sigma, 9000 + d, 1.)
            picks = greedy(net, valid, rows)
            shares.append(sum(a != b for a, b in zip(picks, base)) / len(rows))
        curve.append(dict(sigma=sigma, changed=sorted(shares)[len(shares) // 2]))
        print(curve[-1], flush=True)
    levels = []
    for target in LEVELS:
        for lo, hi in zip(curve, curve[1:]):
            if lo["changed"] <= target <= hi["changed"]:
                w = (math.log(target + 1e-12) - math.log(lo["changed"] + 1e-12)) / \
                    (math.log(hi["changed"] + 1e-12) - math.log(lo["changed"] + 1e-12))
                levels.append(math.exp(math.log(lo["sigma"]) + w * (math.log(hi["sigma"]) - math.log(lo["sigma"]))))
                break
        else:
            raise ValueError(f"No perturbation size reaches {target:.0%} changed choices")
    save(OUT / "calibration.json", dict(target_changed=list(LEVELS), sigma=levels, curve=curve,
                                        rows=len(rows), model_sha256=file_sha256(MODEL)))


# ---------------------------------------------------------------- runs
def costs(folder):
    trucks = [json.loads(x) for x in gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8")]
    ships = json.loads((folder / "ships.json").read_text(encoding="utf8"))
    truck = math.fsum(r["seconds"] for r in trucks) / 60
    ship = math.fsum(s["seconds"] for s in ships) / 60
    return dict(trucks=len(trucks), ships=len(ships), truck_minutes=truck, ship_minutes=ship,
                weighted=truck + VESSEL_WEIGHT * ship)


def run_policy(seed, policy):
    base = ROOT / "inputs" / str(seed)
    folder = ROOT / "runs" / f"{seed}-{policy}"
    started = time.monotonic()
    if policy == "rule":
        result = month_crane_replay.run("SPT_UNGUARDED", False, info_path=base / "input.json", manifest_dir=base,
                                        folder=folder)
    else:
        move = None
        if policy != "base":
            level, direction, sign = policy.split("-")
            sigma = read(OUT / "calibration.json")["sigma"][int(level[1:])]
            move = (sigma, int(direction[1:]), 1. if sign == "p" else -1.)

        def factory(net, **kwargs):
            if move is not None:
                perturb(net, *move)
            return NoWaitPromotionResolver(net, **kwargs)
        result = month_crane_replay.run("trained", False, info_path=base / "input.json", manifest_dir=base,
                                        checkpoint=MODEL, folder=folder, stochastic=False, horizon=HORIZON,
                                        resolver_factory=factory, inference_device="cpu")
    # 2026-11-30 amendment (before any direction result was read): input 9988303 stalls for some policies, so an
    # unfinished run keeps its ledger cost (unfinished trucks and ships counted until the end of the run) and a flag.
    trucks = [json.loads(x) for x in gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8")]
    ships = json.loads((folder / "ships.json").read_text(encoding="utf8"))
    save(OUT / "runs" / f"{seed}-{policy}.json", dict(seed=seed, policy=policy, seconds=time.monotonic() - started,
                                                       model_sha256=None if policy == "rule" else file_sha256(MODEL),
                                                       complete=bool(result["complete"]),
                                                       unfinished_trucks=sum(r["finish"] is None for r in trucks),
                                                       unfinished_ships=sum(s["finish"] is None for s in ships),
                                                       **costs(folder)))


def policies():
    return ["rule", "base"] + [f"l{l}-d{d:02d}-{s}" for l in range(len(LEVELS)) for d in range(DIRECTIONS) for s in "pm"]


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


def run_all(workers):
    commands = [(f"{seed}/{p}", ["run", str(seed), p], ROOT / "logs" / f"{seed}-{p}.log")
                for p in policies() for seed in SEEDS if not (OUT / "runs" / f"{seed}-{p}.json").exists()]
    print(time.strftime("%H:%M:%S"), f"{len(commands)} runs pending", flush=True)
    failed = pool(commands, workers)
    print(time.strftime("%H:%M:%S"), f"runs done, failed {failed}", flush=True)
    summarize()


# ---------------------------------------------------------------- summary
def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else 0.


def reproducibility(d):
    """Mean over input pairs of the correlation, across directions, of the + minus - differences."""
    k = len(d[0])
    rs = [pearson([row[a] for row in d], [row[b] for row in d]) for a in range(k) for b in range(a + 1, k)]
    return sum(rs) / len(rs)


def level_metrics(cost, inputs, level, sigma):
    d = [[cost[(seed, f"l{level}-d{i:02d}-p")]["weighted"] - cost[(seed, f"l{level}-d{i:02d}-m")]["weighted"]
          for seed in inputs] for i in range(DIRECTIONS)]
    r = reproducibility(d)
    rng = random.Random(NOISE_SEED + 7 + level)
    boots = sorted(reproducibility([d[rng.randrange(DIRECTIONS)] for _ in range(DIRECTIONS)]) for _ in range(BOOT))
    k = len(inputs)
    means = [sum(row) / k for row in d]
    grand = sum(means) / len(means)
    msb = k * sum((m - grand) ** 2 for m in means) / (DIRECTIONS - 1)
    msw = sum((x - m) ** 2 for row, m in zip(d, means) for x in row) / (DIRECTIONS * (k - 1))
    same = [(row[a] > 0) == (row[b] > 0) for row in d for a in range(k) for b in range(a + 1, k)]
    sd_within = [math.sqrt(sum((x - m) ** 2 for x in row) / (k - 1)) for row, m in zip(d, means)]
    needed = sorted(4 * (s / abs(m)) ** 2 if m else math.inf for s, m in zip(sd_within, means))
    base_cost = sum(cost[(seed, "base")]["weighted"] for seed in inputs) / k
    return dict(inputs=list(inputs), sigma=sigma, reproducibility=r,
                reproducibility_95=[boots[int(.025 * BOOT)], boots[int(.975 * BOOT) - 1]],
                icc=(msb - msw) / (msb + (k - 1) * msw), same_sign_share=sum(same) / len(same),
                inputs_needed_median=needed[len(needed) // 2],
                mean_abs_difference_percent=100 * sum(abs(x) for row in d for x in row) / (DIRECTIONS * k) / base_cost,
                differences=d)


def summarize():
    cost = {(r["seed"], r["policy"]): r for r in map(read, sorted((OUT / "runs").glob("*.json")))}
    missing = [(s, p) for s in SEEDS for p in policies() if (s, p) not in cost]
    if missing:
        raise ValueError(f"Runs missing: {missing[:5]} ({len(missing)})")
    # Amendment (2026-11-30, before any direction result was read): the judgement uses the inputs on which every run
    # finished all work; all four inputs, unfinished work counted until the end of the run, are reported beside it.
    unfinished = {s: [p for p in policies() if not cost[(s, p)].get("complete", True)] for s in SEEDS}
    complete_inputs = [s for s in SEEDS if not unfinished[s]]
    report = dict(definition=dict(
        cost="final truck minutes + 67 x ship minutes over the three-day input and its drain",
        difference="cost(+ direction) - cost(- direction), per input",
        reproducibility="mean over input pairs of the Pearson correlation across directions of the differences",
        judgement="a level shows a signal when the 95% range of reproducibility (directions resampled) lies above 0",
        amendment="judgement on inputs where every run finished; unfinished runs reported and analysed separately"),
        inputs=list(SEEDS), complete_inputs=complete_inputs,
        unfinished_runs={str(s): v for s, v in unfinished.items()}, base_vs_rule={}, levels={}, levels_all_inputs={})
    for seed in SEEDS:
        rule, base = cost[(seed, "rule")], cost[(seed, "base")]
        report["base_vs_rule"][str(seed)] = dict(rule=rule["weighted"], base=base["weighted"],
                                                 rule_complete=rule.get("complete", True), base_complete=base.get("complete", True),
                                                 relative=(base["weighted"] - rule["weighted"]) / rule["weighted"],
                                                 truck_min_per_truck=(base["truck_minutes"] - rule["truck_minutes"]) / rule["trucks"],
                                                 ship_h_per_ship=(base["ship_minutes"] - rule["ship_minutes"]) / rule["ships"] / 60)
    sigma = read(OUT / "calibration.json")["sigma"]
    signal = []
    for level in range(len(LEVELS)):
        name = f"{LEVELS[level]:.0%}"
        report["levels"][name] = level_metrics(cost, complete_inputs, level, sigma[level])
        report["levels_all_inputs"][name] = level_metrics(cost, list(SEEDS), level, sigma[level])
        signal.append(report["levels"][name]["reproducibility_95"][0] > 0)
    report["judgement"] = ("policy-level signal: estimate the evolution-strategies stage" if any(signal)
                           else "no policy-level signal at these sizes: close this method")
    save(OUT / "summary.json", report)
    print("complete inputs:", complete_inputs, "unfinished runs:", {s: len(v) for s, v in unfinished.items()})
    for title, block in (("judged", report["levels"]), ("all inputs", report["levels_all_inputs"])):
        for name, v in block.items():
            print(f"{title} {name}: sigma {v['sigma']:.4g}, reproducibility {v['reproducibility']:.3f} "
                  f"{[round(x, 3) for x in v['reproducibility_95']]}, icc {v['icc']:.3f}, same sign {v['same_sign_share']:.1%}, "
                  f"inputs needed {v['inputs_needed_median']:.1f}, mean |difference| {v['mean_abs_difference_percent']:.3f}%")
    print("base vs rule:", {s: f"{100 * v['relative']:+.2f}%" for s, v in report["base_vs_rule"].items()})
    print("judgement:", report["judgement"])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["scenarios", "imitate", "calibrate", "run", "all", "summarize"])
    parser.add_argument("seed", nargs="?", type=int)
    parser.add_argument("policy", nargs="?")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.command == "run":
        torch.set_num_threads(1)
    {"scenarios": scenarios, "imitate": imitate, "calibrate": calibrate, "summarize": summarize}.get(args.command, lambda: None)()
    if args.command == "run":
        run_policy(args.seed, args.policy)
    elif args.command == "all":
        run_all(args.workers)
