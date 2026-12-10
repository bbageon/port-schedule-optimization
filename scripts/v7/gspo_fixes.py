"""YR-332-dl: why GSPO did not learn — two single fixes continued from GSPO generation 16, paired with df.

df (gspo_step.py) continued da's GSPO generation 16 with lr 5e-3 and the Adam moments carried over from da. In every
generation its first step lowered the batch's own surrogate (gain -0.10 to -0.35, half the replays clipped) and the
second-epoch gradient was 50-200 times the first: two full-batch steps per generation let stale momentum and the
previous second-epoch correction, not the new batch, set the step. Separately, the 32 replays of a group differ by
sampling luck: on df's generation-16 replays a block's cost varies about 11 times less than the total cost.

Two arms, each one change against its comparator (same start, schedules, seeds, lr 5e-3, 2 epochs, clip 0.02, score):
  fresh        df with a fresh Adam (zero moments, step count 0) in every generation          (comparator: df)
  fresh_block  fresh + block-scope credit: the advantage of a decision is the group z-score of its block's cost
               (block trucks + 67 x every port call with a stream at the block), GSPO per (replay, block)
                                                                                                 (comparator: fresh)
Generation 16's 96 sampled replays are shared by both arms and must reproduce df's generation 16 (costs, choices and
decompressed traces). Evaluation: the greedy policy of generations 17-20 on the three schedules of that generation
(held out from its own training), paired with df's and the start network's greedy runs; validation at 20.
Run with the frozen copy ../yr332-flat-fa00b1f9 as the working directory (PYTHONPATH=src), like gspo_step.py.

  register | status | train [--workers N] [--update-python P] | job <tag> <gen> <seed> <slot> | fit <arm> <gen> | summarize
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gzip
import hashlib
import json
import math
from pathlib import Path
import pickle
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import after_ship_margin as campaign  # noqa: E402

SELF = Path(__file__).resolve()
SCRIPTS = SELF.parent
FIRST, LAST = 16, 20
ARMS = ("fresh", "fresh_block")
LR = 0.005
VALIDATE = (16, 20)
SHIP_WEIGHT = 67
CONFIDENT = math.log(0.99)
SOURCE_OUT = campaign.REPO / "outputs/reports/yr332_gspo16"
SOURCE_ROOT = campaign.CACHE / "gspo16"
DF_OUT = campaign.REPO / "outputs/reports/yr332_gspo_step"
DF_ROOT = campaign.CACHE / "gspo-step"
ES_OUT = campaign.REPO / "outputs/reports/yr332_es_training"
ES_INPUTS = campaign.CACHE / "es-training/inputs"
campaign.ROOT = campaign.CACHE / "gspo-fixes"
campaign.OUT = campaign.REPO / "outputs/reports/yr332_gspo_fixes"
campaign.REG = campaign.OUT / "registration.json"
read, save, sha = campaign.read, campaign.save, campaign.sha
CODE = ("gspo_fixes.py", "gspo_step.py", "group_dispatch_objective.py", "group_dispatch_training.py",
        "after_ship_margin.py", "ship_margin_es.py", "ship_margin_feature.py", "es_training.py", "policy_level_search.py",
        "joint_es_training.py", "replication_reevaluation.py", "confirmation_judgment.py")


def contract():
    df_reg = DF_OUT / "registration.json"
    df = read(df_reg)
    last = read(SOURCE_OUT / "gspo" / f"g{FIRST - 1:02}.json")
    start = SOURCE_ROOT / "gspo" / f"theta-{FIRST:02}.pt"
    if sha(start) != last["model_sha256"] or sha(start) != df["start_sha256"]:
        raise ValueError("Generation-16 GSPO model does not match its records")
    training, validation = df["training"][:LAST - FIRST + 1], df["validation"]
    seeds = [s for g in training for s in g] + validation
    if not all(read(ES_OUT / "runs" / f"{s}-rule.json")["complete"] for s in seeds):
        raise ValueError("An input did not pass the rule screen")
    frozen = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=campaign.FROZEN, text=True).strip()
    return dict(task="YR-332-dl", df_registration_sha256=sha(df_reg), start_sha256=sha(start), start_generation=FIRST,
                generations=LAST, arms=list(ARMS), lr=LR, optimizer="fresh Adam (zero moments, step 0) every generation",
                epochs=df["epochs"], clip=df["clip"], group_size=df["group_size"], seed=df["seed"], score=df["score"],
                block_scope="block trucks (gate to finish) + 67 x minutes of every port call with a stream at the block",
                training=training, validation=validation, validation_generations=list(VALIDATE),
                manifests={str(s): df["manifests"][str(s)] for s in seeds}, code={n: sha(SCRIPTS / n) for n in CODE},
                frozen=frozen, criteria=(
                    "held-out greedy (theta_g on generation g's schedules, g = 17..20; 12 schedules, % vs rule): "
                    "J1 fresh - df <= -1 point 'effect', >= +1 'worse', else 'unclear'; "
                    "J2 fresh_block - fresh likewise; J3 each arm - start likewise ('learned'); "
                    "report: validation at 20, epoch-2 gain, behaviour change, confident share"))


campaign.contract = contract
import group_dispatch_training as gt  # noqa: E402  (chdir to the frozen copy)
from group_dispatch_objective import TraceWriter, advantages, clipped_gain, fit_epoch, log_ratios  # noqa: E402

ct = gt.ct
torch = gt.torch


class BlockWriter(TraceWriter):
    """TraceWriter that also keeps the deciding block of every recorded dispatch (same trace bytes)."""

    def __init__(self, stream, blocks):
        super().__init__(stream)
        self.blocks = blocks

    def append(self, sample):
        self.blocks.append(sample.global_observation["decision_block"])
        super().append(sample)


def model_at(tag, g):
    return SOURCE_ROOT / "gspo" / f"theta-{FIRST:02}.pt" if g == FIRST else campaign.ROOT / tag / f"theta-{g:02}.pt"


def folder_of(tag, g, seed, slot):
    if tag == "shared":
        return campaign.ROOT / "shared" / f"g{g:02}" / str(seed) / str(slot)
    return campaign.ROOT / tag / f"g{g:02}" / str(seed) / str(slot)


def content_sha256(path):
    digest = hashlib.sha256()
    with gzip.open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def layout(seed):
    info = read(ES_INPUTS / str(seed) / "input.json")
    with gzip.open(ES_INPUTS / str(seed) / info["path"], "rt", encoding="utf8") as stream:
        doc = json.load(stream)
    order = defaultdict(list)
    for rows in doc["vessels_by_day"].values():
        for row in rows:
            order[row["ship"]].append(row["block"])
    return {e["job_id"]: e["block"] for e in doc["schedule"]}, order


def block_costs(folder, seed):
    """Block scope: the block's trucks + 67 x the whole time of every port call with a stream at the block.

    Returns the costs and the block trucks' sum, which must equal the replay's truck minutes."""
    block_of, order = layout(seed)
    cost, trucks_only = defaultdict(float), 0.
    with gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8") as stream:
        for line in stream:
            r = json.loads(line)
            cost[block_of[r["job"]]] += r["seconds"] / 60
            trucks_only += r["seconds"] / 60
    for r in read(folder / "ships.json"):
        where = order[r["ship"]]
        if len(where) != len(r["stream_finishes"]):
            raise ValueError(f"Stream ledger mismatch for {r['ship']}")
        for b in set(where):
            cost[b] += SHIP_WEIGHT * r["seconds"] / 60
    return dict(sorted(cost.items())), trucks_only


def replay(folder, model, info, manifests, rng, horizon, seed):
    """group_dispatch_training.replay with the deciding block of every sampled dispatch kept beside the trace."""
    folder.mkdir(parents=True, exist_ok=True)
    ct.smf.install(ct.mcr)
    ct.smf.registry.clear()
    trace, blocks = folder / "actions.gz", []
    tmp = trace.with_suffix(".partial")
    with gzip.open(tmp, "wb", compresslevel=1) if rng is not None else nullcontext(None) as stream:
        writer = BlockWriter(stream, blocks) if rng is not None else None

        def factory(net, **kwargs):
            resolver = ct.est.NoWaitPromotionResolver(net, **kwargs)
            if writer is not None:
                resolver.collect = True
                resolver.collect_until = float("inf")
                resolver.samples = writer
            return resolver

        start = time.monotonic()
        result = ct.mcr.run("trained", False, info_path=info, manifest_dir=manifests, folder=folder,
                            checkpoint=model, horizon=horizon, stochastic=rng is not None, sample_seed=rng or 0,
                            resolver_factory=factory, inference_device="cpu")
        if writer is not None:
            writer.flush()
            if writer.count != result["resolver"].nontrivial or len(blocks) != writer.count:
                raise ValueError("Not every stochastic dispatch was recorded with its block")
    row = dict(**ct.est.pls.costs(folder), choices=writer.count if writer else None,
               complete=result["complete"], seconds=time.monotonic() - start,
               unfinished_trucks=sum(r["finish"] is None for r in result["trucks"]),
               unfinished_ships=sum(r["finish"] is None for r in result["ships"]),
               manifest=read(info)["sha256"], model=sha(model), sampling_seed=rng)
    if writer is not None:
        tmp.replace(trace)
        path = folder / "blocks.json.gz"
        with gzip.open(path, "wt", encoding="utf8") as stream:
            json.dump(blocks, stream)
        row.update(trace_sha256=sha(trace), trace_content_sha256=content_sha256(trace), blocks_sha256=sha(path))
        costs, trucks_only = block_costs(folder, seed)
        if not math.isclose(trucks_only, row["truck_minutes"], rel_tol=1e-9) or not set(blocks) <= set(costs):
            raise ValueError("Block ledger does not match the replay")
        row["block_costs"] = costs
    else:
        row["trace_sha256"] = None
    return row


def job(tag, g, seed, slot, cfg):
    folder = folder_of(tag, g, seed, slot)
    model = model_at("fresh" if tag in ("shared", "start") else tag, g if tag not in ("shared", "start") else FIRST)
    manifests = ES_INPUTS / str(seed)
    info, horizon, expected = manifests / "input.json", ct.est.pls.HORIZON, cfg["manifests"][str(seed)]
    if read(info)["sha256"] != expected:
        raise ValueError("Unregistered input")
    rng = None if slot < 0 else cfg["seed"] + seed * 1000 + slot
    receipt = folder / "receipt.json"
    if receipt.exists():
        row = read(receipt)
        if (row["model"] != sha(model) or row["manifest"] != expected or row["sampling_seed"] != rng
                or row["registration"] != sha(campaign.REG)
                or (rng is not None and row["trace_sha256"] != sha(folder / "actions.gz"))):
            raise ValueError(f"Stale rollout: {receipt}")
        return
    row = replay(folder, model, info, manifests, rng, horizon, seed)
    if tag == "shared":     # df generation 16 ran the same model, input and sampling seed
        df = read(DF_ROOT / "gspo" / f"g{FIRST:02}" / str(seed) / str(slot) / "receipt.json")
        same = (row["weighted"] == df["weighted"] and row["choices"] == df["choices"]
                and row["trace_content_sha256"] == content_sha256(DF_ROOT / "gspo" / f"g{FIRST:02}" / str(seed)
                                                                  / str(slot) / "actions.gz"))
        row["reproduces_df"] = same
        if not same:
            save(folder / "mismatch.json", dict(mine=row, df=df))
            raise ValueError(f"Generation-16 replay differs from df: {seed}/{slot}")
    save(receipt, dict(**row, registration=sha(campaign.REG)))


def group_rows(tag, g, seed, cfg):
    directory = folder_of("shared" if g == FIRST else tag, g, seed, 0).parent
    model, registry = sha(model_at(tag, g)), sha(campaign.REG)
    rows = []
    for i in range(cfg["group_size"]):
        f = directory / str(i)
        row = read(f / "receipt.json")
        if (row["model"] != model or row["registration"] != registry or row["manifest"] != cfg["manifests"][str(seed)]
                or row["trace_sha256"] != sha(f / "actions.gz") or row["sampling_seed"] != cfg["seed"] + seed * 1000 + i
                or row["blocks_sha256"] != sha(f / "blocks.json.gz")):
            raise ValueError(f"Incompatible training trace: {f}")
        rows.append((f, row))
    return rows


def block_advantages(rows):
    names = sorted({b for _, r in rows for b in r["block_costs"]})
    table = {b: advantages([r["block_costs"].get(b, 0.) for _, r in rows]) for b in names}
    return [{b: table[b][k] for b in names} for k in range(len(rows))]


def fit_epoch_blocks(net, opt, episodes, epsilon, *, check_behavior):
    """GSPO with one sequence per (replay, block): the block's mean log ratio, its own advantage, equal weights."""
    opt.zero_grad(set_to_none=True)
    sequences = sum(len(Counter(blocks)) for _, _, blocks, _ in episodes)
    replay_error = clipped_fraction = gain_total = 0.
    for path, count, blocks, adv in episodes:
        if len(blocks) != count:
            raise ValueError(f"Block list does not match the trace: {path}")
        sums, seen = defaultdict(float), 0
        with torch.no_grad():
            for chunk in log_ratios(net, path):
                values = chunk.double().cpu().tolist()
                for b, v in zip(blocks[seen:seen + len(values)], values):
                    sums[b] += v
                seen += len(values)
                if check_behavior:
                    replay_error = max(replay_error, chunk.abs().max().item())
        if seen != count:
            raise ValueError("Truncated GSPO trajectory")
        counts, weight = Counter(blocks), {}
        for b, n in counts.items():
            mean = torch.tensor(sums[b] / n, dtype=torch.float64, requires_grad=True)
            gain = clipped_gain(mean, adv[b], epsilon)
            slope, = torch.autograd.grad(gain, mean)
            if not torch.isfinite(slope) or not torch.isfinite(gain):
                raise ValueError("Nonfinite block sequence ratio")
            gain_total += gain.item() / sequences
            clipped_fraction += float((mean.item() > math.log1p(epsilon) if adv[b] > 0 else
                                       mean.item() < math.log1p(-epsilon)) and adv[b] != 0) / sequences
            weight[b] = slope.item() / (sequences * n)
        if not any(weight.values()):
            continue
        seen = 0
        for chunk in log_ratios(net, path):
            w = torch.tensor([weight[b] for b in blocks[seen:seen + chunk.numel()]], dtype=chunk.dtype,
                             device=chunk.device)
            seen += chunk.numel()
            loss = -(w * chunk).sum()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite policy loss")
            loss.backward()
    if check_behavior and replay_error > 0.001:
        raise ValueError(f"Behavior policy log-probabilities failed replay: {replay_error}")
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
    if any(any(a.values()) for _, _, _, a in episodes):
        opt.step()
    return dict(gain=gain_total, clipped_share=clipped_fraction, grad_norm=float(norm),
                replay_error=replay_error if check_behavior else None, sequences=sequences)


def behaviour_change(model, traces, device):
    """Mean over replays of |mean log ratio| of the new model on the batch (as dj measured it)."""
    net = ct.est.restore(model, device=device)[0]
    values = []
    with torch.no_grad():
        for path, count in traces:
            values.append(abs(sum(chunk.double().sum().item() for chunk in log_ratios(net, path)) / count))
    return sum(values) / len(values)


def confident_share(traces):
    """Share of recorded dispatches whose sampled joint choice had behaviour probability above 0.99."""
    high = total = 0
    for path, _ in traces:
        with gzip.open(path, "rb") as stream:
            while True:
                try:
                    _, _, _, old = pickle.load(stream)
                except EOFError:
                    break
                high += int((old > CONFIDENT).sum())
                total += old.size
    return high / total


def fit(arm, g, cfg):
    if arm not in ARMS:
        raise ValueError(arm)
    current, target = model_at(arm, g), model_at(arm, g + 1)
    episodes, traces, summaries = [], [], []
    for seed in cfg["training"][g - FIRST]:
        rows = group_rows(arm, g, seed, cfg)
        costs = [r["weighted"] for _, r in rows]
        if arm == "fresh":
            for (f, r), adv in zip(rows, advantages(costs), strict=True):
                episodes.append((f / "actions.gz", r["choices"], adv))
        else:
            for (f, r), adv in zip(rows, block_advantages(rows), strict=True):
                with gzip.open(f / "blocks.json.gz", "rt", encoding="utf8") as stream:
                    episodes.append((f / "actions.gz", r["choices"], json.load(stream), adv))
        traces += [(f / "actions.gz", r["choices"]) for f, r in rows]
        summaries.append(dict(seed=seed, low=min(costs), high=max(costs), unfinished=sum(not r["complete"] for _, r in rows),
                              decisions=sum(r["choices"] for _, r in rows)))
    device = gt.device_for("train", "cuda" if torch.cuda.is_available() else "cpu")
    start = time.monotonic()
    net, _, template = ct.est.restore(current, device=device)
    optimizer = torch.optim.Adam(ct.est.policy_params(net), lr=cfg["lr"])   # fresh moments every generation
    if arm == "fresh":
        stats = [fit_epoch(net, optimizer, episodes, "gspo", cfg["clip"], check_behavior=(e == 0))
                 for e in range(cfg["epochs"])]
    else:
        stats = [fit_epoch_blocks(net, optimizer, episodes, cfg["clip"], check_behavior=(e == 0))
                 for e in range(cfg["epochs"])]
    template.update(state_dict={k: v.detach().cpu() for k, v in net.state_dict().items()}, arm=arm,
                    group_optimizer=optimizer.state_dict(), group_stats=stats, registration=sha(campaign.REG),
                    parent_sha256=sha(current))
    temp = target.with_suffix(".partial")
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(template, temp)
    temp.replace(target)
    save(campaign.OUT / arm / f"g{g:02}.json", dict(
        generation=g, arm=arm, groups=summaries, epochs=stats, lr=cfg["lr"],
        behaviour_change=behaviour_change(target, traces, device), confident_share=confident_share(traces),
        model_sha256=sha(target), parent_sha256=sha(current), registration=sha(campaign.REG), device=device,
        seconds=time.monotonic() - start))


def run_jobs(jobs, workers):
    def run(item):
        tag, g, seed, slot = item
        path = campaign.ROOT / "logs" / f"{tag}-{g}-{seed}-{slot}.log"
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("a", encoding="utf8") as log:
            subprocess.run([sys.executable, "-X", "utf8", str(SELF), "job", tag, str(g), str(seed), str(slot)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run, jobs))


def fitted(arm, g):
    receipt = campaign.OUT / arm / f"g{g:02}.json"
    if not receipt.exists():
        return False
    r = read(receipt)
    if (r["model_sha256"] != sha(model_at(arm, g + 1)) or r["parent_sha256"] != sha(model_at(arm, g))
            or r["registration"] != sha(campaign.REG)):
        raise ValueError(f"Invalid saved generation {arm} {g}")
    return True


def train(workers, updater):
    cfg = campaign.verified()
    sets = cfg["training"]
    first = [("shared", FIRST, s, i) for s in sets[0] for i in range(cfg["group_size"])]
    first += [("start", FIRST, s, -1) for k in range(1, LAST - FIRST + 1) for s in sets[k]]
    run_jobs(first, workers)
    print(time.strftime("%H:%M:%S"), "generation 16 replays done (reproduce df)", flush=True)
    for g in range(FIRST, LAST):
        pending = [arm for arm in ARMS if not fitted(arm, g)]
        procs = [subprocess.Popen([updater, "-X", "utf8", str(SELF), "fit", arm, str(g)]) for arm in pending]
        if any(p.wait() for p in procs):
            raise RuntimeError(f"Update failed at generation {g}")
        for arm in ARMS:
            r = read(campaign.OUT / arm / f"g{g:02}.json")
            print(time.strftime("%H:%M:%S"), f"{arm} g{g}->{g + 1}: gain after step 1 {r['epochs'][1]['gain']:+.4f}, "
                  f"behaviour change {r['behaviour_change']:.4f}, confident {r['confident_share']:.3f}", flush=True)
        n = g + 1
        jobs = []
        for arm in ARMS:
            jobs += [(arm, n, s, -1) for s in sets[n - FIRST]]
            if n < LAST:
                jobs += [(arm, n, s, i) for s in sets[n - FIRST] for i in range(cfg["group_size"])]
            if n in cfg["validation_generations"]:
                jobs += [(arm, n, s, -1) for s in cfg["validation"]]
        run_jobs(jobs, workers)
        print(time.strftime("%H:%M:%S"), f"generation {n} replays done", flush=True)
    summarize()
    print(time.strftime("%H:%M:%S"), "all done", flush=True)


def pct(row, rule):
    return 100 * (row["weighted"] / rule["weighted"] - 1)


def summarize():
    cfg = read(campaign.REG)
    sets = cfg["training"]
    rule = {s: read(ES_OUT / "runs" / f"{s}-rule.json") for g in sets for s in g}
    rule.update({s: read(ES_OUT / "runs" / f"{s}-rule.json") for s in cfg["validation"]})
    held, missing = defaultdict(dict), []
    for g in range(FIRST + 1, LAST + 1):
        for s in sets[g - FIRST]:
            paths = dict(df=DF_ROOT / "gspo" / f"g{g:02}" / str(s) / "-1/receipt.json",
                         start=campaign.ROOT / "start" / f"g{FIRST:02}" / str(s) / "-1/receipt.json",
                         **{arm: folder_of(arm, g, s, -1) / "receipt.json" for arm in ARMS})
            for name, p in paths.items():
                if p.exists():
                    held[name][f"{g}-{s}"] = pct(read(p), rule[s])
                else:
                    missing.append(f"{name} {g}-{s}")
    keys = sorted(set.intersection(*(set(v) for v in held.values()))) if held else []
    mean = {k: (sum(v[x] for x in keys) / len(keys) if keys else None) for k, v in held.items()}

    def judge(a, b):
        if mean.get(a) is None or mean.get(b) is None:
            return None
        d = mean[a] - mean[b]
        return dict(difference=d, verdict="effect" if d <= -1 else "worse" if d >= 1 else "unclear")

    validation = {}
    for name, root in (("df", DF_ROOT / "gspo" / f"g{LAST:02}"), ("start", SOURCE_ROOT / "gspo" / f"g{FIRST:02}"),
                       *((arm, campaign.ROOT / arm / f"g{LAST:02}") for arm in ARMS)):
        paths = [root / str(s) / "-1/receipt.json" for s in cfg["validation"]]
        if all(p.exists() for p in paths):
            validation[name] = 100 * (sum(read(p)["weighted"] for p in paths)
                                      / sum(rule[s]["weighted"] for s in cfg["validation"]) - 1)
    generations = {arm: [read(p) for p in sorted((campaign.OUT / arm).glob("g[0-9][0-9].json"))] for arm in ARMS}
    save(campaign.OUT / "summary.json", dict(
        held_out=dict(schedules=keys, missing=missing, mean_vs_rule=mean, per_schedule=held),
        judgements=dict(J1_fresh_vs_df=judge("fresh", "df"), J2_block_vs_fresh=judge("fresh_block", "fresh"),
                        J3_fresh_vs_start=judge("fresh", "start"), J3_block_vs_start=judge("fresh_block", "start")),
        validation_at_20_vs_rule=validation, generations=generations))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["register", "status", "train", "job", "fit", "summarize"])
    parser.add_argument("args", nargs="*")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--update-python", default=sys.executable)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "register":
        if campaign.REG.exists():
            campaign.verified()
        else:
            save(campaign.REG, contract())
        print(sha(campaign.REG))
    elif args.command == "status":
        campaign.verified()
        print(json.dumps({arm: len(list((campaign.OUT / arm).glob("g[0-9][0-9].json"))) for arm in ARMS}))
    elif args.command == "train":
        train(args.workers, args.update_python)
    elif args.command == "job":
        tag, g, seed, slot = args.args
        job(tag, int(g), int(seed), int(slot), read(campaign.REG))
    elif args.command == "fit":
        fit(args.args[0], int(args.args[1]), campaign.verified())
    else:
        summarize()
