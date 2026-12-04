"""YR-332-ci stage 1: does a same-schedule baseline make the PPO update direction consistent? (measurement only)

A fixed stochastic policy (the rule-imitation network that YR-332-cj started from) runs eight new three-day
schedules (7,500 trucks a day) eight times each with different sampling seeds. No weight changes. For a fixed sample
of recorded decisions, the policy-gradient direction g = sum_i A_i * grad log pi(choices_i | state_i) over the policy
parameters (embedding, attention blocks, actor head) is computed per schedule, under two returns and three baselines:

  returns    end     weighted minutes (truck + 67 x vessel, whole terminal) from the decision time until all work is done
             30min   weighted minutes the whole terminal accrues in the 30 minutes after the decision
  baselines  none      A = -R
             critic    A = V(s) - R; value head refitted on the other half of the schedules (state only, as in PPO)
             schedule  A = mean over the other runs of the same schedule of R at the same clock time - R
                       (input-dependent: it knows the schedule, never the action of this run)

Agreement = mean pairwise cosine of the per-schedule directions, with a 95% range from resampling schedules.
Pre-registered pass for stage 2: 'end/schedule' has a lower bound above 0 and a higher mean than 'end/critic'.
Run with the frozen copy ../yr332-flat-fa00b1f9 as the working directory.

  seeds | build <seed> | run <seed> <k> | collect [--workers N] | analyze | all [--workers N]
"""
import argparse
from itertools import combinations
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
import numpy as np  # noqa: E402
import torch  # noqa: E402
import month_crane_replay  # noqa: E402
import joint_turnaround_train as jtt  # noqa: E402
from month_crane_input import build  # noqa: E402
from value_stability import restore  # noqa: E402
from yard_rl.v7.crane.actor_critic import pack_states  # noqa: E402
from yard_rl.v7.crane.no_wait_promotion import NoWaitPromotionResolver  # noqa: E402
from yard_rl.v7.crane.on_policy import action_statistics  # noqa: E402
from yard_rl.v7.crane.value_normalization import fit_value_head, restart_value_head  # noqa: E402
from yard_rl.v7.ppo.continuous import make_plan  # noqa: E402
from yard_rl.v7.stage.seed_bundle import file_sha256  # noqa: E402

pls = est.pls
FROZEN, REPO = est.FROZEN, est.REPO
OUT = REPO / "outputs/reports/yr332_input_baseline"
ROOT = REPO / "build/yr332_joint_turnaround/input-baseline"
MODEL, MODEL_SHA = est.START, est.START_SHA          # rule imitation (YR-332-ch), the start of YR-332-cj
LOAD, SCHEDULES, RUNS, KEEP, MIN_RUNS = 7500, 8, 8, 4096, 4
SAMPLING_SEED, SHUFFLE_SEED, CRITIC_SEED, BOOT_SEED = 33213000, 33213100, 33213200, 33213300
SCALE, CRITIC_SAMPLES, BOOT = 1e6, 16384, 2000
WINDOW_S = 1800
RETURNS, BASELINES = ("end", "30min"), ("none", "critic", "schedule")
VARIANTS = [f"{r}/{b}" for r in RETURNS for b in BASELINES]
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


# ---------------------------------------------------------------- schedules
def seeds():
    """Eight new diagnostic seeds whose three day seeds appear nowhere in the repository's text files."""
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
        if len(kept) == SCHEDULES:
            break
    save(OUT / "seeds.json", dict(
        rule=(f"random.Random({SHUFFLE_SEED}) shuffle of {BAND[0]}..{BAND[1]}; keep a seed when it and its three day "
              "seeds appear in none of the scanned files and avoid the seeds kept before; first eight"),
        schedules=kept, scanned_files=files, band_values_found=len(found),
        code=subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip(),
        script_sha256=file_sha256(Path(__file__))))
    note(f"seeds: {kept}")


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


# ---------------------------------------------------------------- one stochastic run (no learning)
def run_one(seed, k):
    if file_sha256(MODEL) != MODEL_SHA:
        raise ValueError("The rule-imitation network changed")
    base = ROOT / "inputs" / str(seed)
    folder = ROOT / "runs" / f"{seed}-{k}"
    sampling = SAMPLING_SEED + 100 * read(OUT / "seeds.json")["schedules"].index(seed) + k
    started = time.monotonic()
    out = month_crane_replay.run("trained", False, info_path=base / "input.json", manifest_dir=base, checkpoint=MODEL,
                                 folder=folder, stochastic=True, sample_seed=sampling, horizon=pls.HORIZON,
                                 target_scale=SCALE, resolver_factory=NoWaitPromotionResolver, inference_device="cpu")
    resolver = out["resolver"]
    record = dict(seed=seed, run=k, sampling_seed=sampling, complete=bool(out["complete"]), decisions=resolver.decisions,
                  recorded=len(resolver.samples), **pls.costs(folder))
    if out["complete"]:
        samples = resolver.samples
        keep = sorted(torch.randperm(len(samples), generator=torch.Generator().manual_seed(sampling + 500000))[:KEEP].tolist())
        path = folder / "samples.json.gz"
        with gzip.open(path, "wt", encoding="utf8", newline="\n") as stream:
            json.dump(dict(horizon=pls.HORIZON, scale=SCALE,
                           samples=[jtt.encode(samples[i], pls.HORIZON) for i in keep]), stream)
        record.update(kept=len(keep), samples_sha256=file_sha256(path))
    record["seconds"] = time.monotonic() - started
    save(OUT / "runs" / f"{seed}-{k}.json", record)


def collect(workers):
    seeds()
    plan = read(OUT / "seeds.json")["schedules"]
    failed = pool([(f"build {s}", ["build", str(s)], ROOT / "logs" / f"build-{s}.log") for s in plan
                   if not (ROOT / "inputs" / str(s) / "input.json").exists()], workers)
    if failed:
        raise RuntimeError(f"Input builds failed: {failed}")
    failed = pool([(f"{s}/{k}", ["run", str(s), str(k)], ROOT / "logs" / f"{s}-{k}.log") for s in plan for k in range(RUNS)
                   if not (OUT / "runs" / f"{s}-{k}.json").exists()], workers)
    if failed:
        raise RuntimeError(f"Runs failed: {failed}")


# ---------------------------------------------------------------- returns from the ledgers
class Remaining:
    """Weighted minutes still to accrue after time t in one finished run (truck gate->finish, vessel start->finish)."""

    def __init__(self, folder):
        trucks = [json.loads(x) for x in gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8")]
        ships = json.loads((folder / "ships.json").read_text(encoding="utf8"))
        self.parts = []
        for rows, start, weight in ((trucks, "gate", 1.0), (ships, "start", float(pls.VESSEL_WEIGHT))):
            begin = np.sort(np.array([r[start] for r in rows], dtype=np.float64))
            end = np.sort(np.array([r["finish"] for r in rows], dtype=np.float64))
            suffix = lambda a: np.concatenate([np.cumsum(a[::-1])[::-1], [0.]])  # noqa: E731
            self.parts.append((begin, suffix(begin), end, suffix(end), weight))

    def __call__(self, t):
        t = np.asarray(t, dtype=np.float64)
        total = np.zeros_like(t)
        for begin, begin_sum, end, end_sum, weight in self.parts:
            i = np.searchsorted(end, t, side="right")
            j = np.searchsorted(begin, t, side="right")
            n_end, n_begin = len(end) - i, len(begin) - j
            total += weight * (end_sum[i] - begin_sum[j] - t * (n_end - n_begin))
        return total / 60


def analyze():
    torch.set_num_threads(16)
    plan = read(OUT / "seeds.json")["schedules"]
    runs = {s: [read(OUT / "runs" / f"{s}-{k}.json") for k in range(RUNS)] for s in plan}
    usable = {s: [r["run"] for r in rows if r["complete"]] for s, rows in runs.items()}
    kept = [s for s in plan if len(usable[s]) >= MIN_RUNS]
    if len(kept) < 4:
        raise RuntimeError(f"Only {len(kept)} schedules have {MIN_RUNS}+ finished runs")
    clocks = {(s, k): Remaining(ROOT / "runs" / f"{s}-{k}") for s in kept for k in usable[s]}
    data = {}                                    # schedule -> list of (sample, t, run)
    check = 0.
    for s in kept:
        rows = []
        for k in usable[s]:
            path = ROOT / "runs" / f"{s}-{k}" / "samples.json.gz"
            if file_sha256(path) != read(OUT / "runs" / f"{s}-{k}.json")["samples_sha256"]:
                raise ValueError("Stored decisions changed after the run")
            with gzip.open(path, "rt", encoding="utf8") as stream:
                document = json.load(stream)
            for obj in document["samples"]:
                sample = jtt.decode(obj)
                rows.append((sample, sample.state.time_fraction * document["horizon"], k))
        t = np.array([x[1] for x in rows])
        run = np.array([x[2] for x in rows])
        own, later = np.empty(len(rows)), np.empty(len(rows))
        for k in usable[s]:
            ix = run == k
            own[ix] = clocks[(s, k)](t[ix])
            later[ix] = clocks[(s, k)](t[ix] + WINDOW_S)
        target = np.array([x[0].target for x in rows]) * SCALE
        check = max(check, float(np.max(np.abs(own + target) / np.maximum(own, 1.))))
        data[s] = dict(rows=rows, t=t, run=run, R={"end": own, "30min": own - later})
    if check > 1e-6:
        raise ValueError(f"Ledger returns disagree with the recorded decision targets ({check})")
    # same-schedule baseline: the other runs of this schedule at the same clock time
    for s in kept:
        d = data[s]
        others = {k: [j for j in usable[s] if j != k] for k in usable[s]}
        d["schedule"] = {}
        for ret in RETURNS:
            base = np.empty(len(d["t"]))
            for k in usable[s]:
                ix = d["run"] == k
                tt = d["t"][ix]
                values = [clocks[(s, j)](tt) - (clocks[(s, j)](tt + WINDOW_S) if ret == "30min" else 0.) for j in others[k]]
                base[ix] = np.mean(values, axis=0)
            d["schedule"][ret] = base
    # state-only critic, cross-fitted by schedule halves
    folds = [kept[0::2], kept[1::2]]
    critic_report = {}
    for ret in RETURNS:
        for f, fold in enumerate(folds):
            train = [(x[0], -r / 1e3) for s in kept if s not in fold for x, r in zip(data[s]["rows"], data[s]["R"][ret])]
            pick = random.Random(CRITIC_SEED + 10 * f + RETURNS.index(ret)).sample(range(len(train)), min(CRITIC_SAMPLES, len(train)))
            batch = []
            for i in pick:
                sample, y = train[i]
                sample.target = float(y)
                batch.append(sample)
            net = restore(MODEL)[0]
            restart_value_head(net, seed=CRITIC_SEED + 100 + f)
            critic_report[f"{ret}/fold{f}"] = fit_value_head(net, batch, seed=CRITIC_SEED + 200 + f)
            with torch.no_grad():
                for s in fold:
                    rows = data[s]["rows"]
                    values = torch.cat([net(pack_states([x[0].state for x in rows[b:b + 256]]))[1]
                                        for b in range(0, len(rows), 256)]).double().numpy()
                    data[s].setdefault("critic", {})[ret] = -values * 1e3
    # policy-gradient directions per schedule and variant
    net = restore(MODEL)[0]
    params = est.policy_params(net)
    directions = {v: {} for v in VARIANTS}
    deviation, steps_total, spread = 0, 0, {v: [] for v in VARIANTS}
    for s in kept:
        d = data[s]
        adv = {}
        for ret in RETURNS:
            r = d["R"][ret]
            adv[f"{ret}/none"] = -r
            adv[f"{ret}/critic"] = d["critic"][ret] - r
            adv[f"{ret}/schedule"] = d["schedule"][ret] - r
        for v in VARIANTS:
            spread[v].append(float(np.std(adv[v])))
        sums = {v: [torch.zeros_like(p) for p in params] for v in VARIANTS}
        rows = d["rows"]
        for b in range(0, len(rows), 64):
            batch = [x[0] for x in rows[b:b + 64]]
            logits, _ = net(pack_states([x.state for x in batch]))
            logp, _ = action_statistics(logits, batch)
            with torch.no_grad():
                for row, sample in zip(logits, batch):
                    for allowed, chosen in zip(sample.masks, sample.choices):
                        steps_total += 1
                        deviation += int(allowed[int(row[allowed].argmax())] != chosen)
            for n, v in enumerate(VARIANTS):
                weight = torch.tensor(adv[v][b:b + len(batch)], dtype=logp.dtype)
                grads = torch.autograd.grad((weight * logp).sum(), params, retain_graph=n < len(VARIANTS) - 1,
                                            allow_unused=True)
                for acc, g in zip(sums[v], grads):
                    if g is not None:
                        acc += g
        for v in VARIANTS:
            directions[v][s] = torch.cat([g.reshape(-1) for g in sums[v]]).double().numpy()
        note(f"directions for {s} done")
    report = {}
    rng = np.random.default_rng(BOOT_SEED)
    for v in VARIANTS:
        g = np.stack([directions[v][s] for s in kept])
        unit = g / np.linalg.norm(g, axis=1, keepdims=True)
        cos = unit @ unit.T
        n = len(kept)
        pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
        boots = []
        for _ in range(BOOT):
            idx = rng.integers(0, n, n)
            vals = [cos[idx[a], idx[b]] for a, b in pairs if idx[a] != idx[b]]
            if vals:
                boots.append(float(np.mean(vals)))
        boots.sort()
        halves = [float(np.dot(g[list(a)].sum(0), g[[i for i in range(n) if i not in a]].sum(0))
                        / np.linalg.norm(g[list(a)].sum(0)) / np.linalg.norm(g[[i for i in range(n) if i not in a]].sum(0)))
                  for a in combinations(range(n), n // 2) if 0 in a]
        mean = g.mean(0)
        noise = ((g - mean) ** 2).sum(1).mean() * n / (n - 1)
        report[v] = dict(agreement=float(np.mean([cos[a, b] for a, b in pairs])),
                         agreement_95=[boots[int(.025 * len(boots))], boots[int(.975 * len(boots)) - 1]],
                         split_half_cosine=float(np.mean(halves)), signal_to_noise=float(np.dot(mean, mean) * n / noise),
                         advantage_sd_minutes=float(np.mean(spread[v])))
    primary, rival = report["end/schedule"], report["end/critic"]
    passed = primary["agreement_95"][0] > 0 and primary["agreement"] > rival["agreement"]
    save(OUT / "summary.json", dict(
        definition=__doc__.strip().splitlines()[0], schedules=kept, runs_per_schedule={str(s): usable[s] for s in kept},
        unfinished_runs={str(s): [r["run"] for r in rows if not r["complete"]] for s, rows in runs.items()},
        decisions_per_schedule={str(s): len(data[s]["rows"]) for s in kept}, sampled_steps=steps_total,
        share_of_sampled_steps_not_highest_score=deviation / max(steps_total, 1), ledger_check_max_relative=check,
        critic=critic_report, variants=report, primary="end/schedule", rival="end/critic",
        decision="stage 2 (PPO training) may proceed" if passed else "stop: no consistent direction"))
    for v in VARIANTS:
        x = report[v]
        print(f"{v:16s} agreement {x['agreement']:+.3f} [{x['agreement_95'][0]:+.3f}, {x['agreement_95'][1]:+.3f}] "
              f"split-half {x['split_half_cosine']:+.3f} snr {x['signal_to_noise']:.2f}")
    print("deviation share", round(deviation / max(steps_total, 1), 4), "| decision:", "pass" if passed else "stop")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["seeds", "build", "run", "collect", "analyze", "all"])
    parser.add_argument("a", nargs="?")
    parser.add_argument("b", nargs="?")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.command in ("build", "run"):
        torch.set_num_threads(1)
    if args.command == "seeds":
        seeds()
    elif args.command == "build":
        build_input(int(args.a))
    elif args.command == "run":
        run_one(int(args.a), int(args.b))
    elif args.command == "collect":
        collect(args.workers)
    elif args.command == "analyze":
        analyze()
    else:
        collect(args.workers)
        analyze()
