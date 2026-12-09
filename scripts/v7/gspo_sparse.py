"""YR-332-dg: GSPO with sparse exploration, paired with YR-332-dj (gspo_adaptive.py).

Same start (da generation-16 weights and Adam state), the same 24 unused three-day schedules for generations 16..23,
validation and month evaluation as df, and the same behaviour-controlled learning rate as YR-332-dj (gspo_adaptive.py:
start 3e-4, halve above a mean |log ratio| of 0.02, x1.5 below 0.005). One change against dj: in the stochastic
training replays only a
SHARE of the dispatch decisions are sampled from the policy (chosen by a separate per-replay random stream); the
others take the top choice, as in evaluation. Only sampled decisions are recorded and enter the GSPO update.
Greedy replays (validation, development and reserved months) are unaffected. Run from the frozen copy
../yr332-flat-fa00b1f9 (PYTHONPATH=src), like gspo_step.py.

  register | status | train [--workers N] [--update-python P] | job <gen> <seed> <slot> | fit <gen> | reserved | summarize
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gzip
import json
from pathlib import Path
import random
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import after_ship_margin as campaign  # noqa: E402

SELF = Path(__file__).resolve()
SCRIPTS = SELF.parent
ARM = "gspo"
FIRST, LAST, PER = 16, 24, 3
PAIR_LR, LR = 0.005, 0.0003
TARGET, HIGH, LOW, DOWN, UP, LR_MIN, LR_MAX = 0.01, 0.02, 0.005, 0.5, 1.5, 3e-5, 5e-3
SHARE = 0.03
VALIDATE = (16, 20, 24)
MARGIN = 1.0
SOURCE_OUT = campaign.REPO / "outputs/reports/yr332_gspo16"
SOURCE_ROOT = campaign.CACHE / "gspo16"
PAIR_OUT = campaign.REPO / "outputs/reports/yr332_gspo_step"
PAIR_ROOT = campaign.CACHE / "gspo-step"
TWIN_OUT = campaign.REPO / "outputs/reports/yr332_gspo_adaptive"
TWIN_ROOT = campaign.CACHE / "gspo-adaptive"
ES_OUT = campaign.REPO / "outputs/reports/yr332_es_training"
ES_INPUTS = campaign.CACHE / "es-training/inputs"
campaign.ROOT = campaign.CACHE / "gspo-sparse"
campaign.OUT = campaign.REPO / "outputs/reports/yr332_gspo_sparse"
campaign.REG = campaign.OUT / "registration.json"
read, save, sha = campaign.read, campaign.save, campaign.sha
CODE = ("gspo_sparse.py", "group_dispatch_objective.py", "group_dispatch_training.py", "after_ship_margin.py",
        "ship_margin_es.py", "ship_margin_feature.py", "es_training.py", "policy_level_search.py",
        "joint_es_training.py", "replication_reevaluation.py", "confirmation_judgment.py")


def contract():
    pair = read(PAIR_OUT / "registration.json")
    source_reg = SOURCE_OUT / "registration.json"
    start = SOURCE_ROOT / ARM / f"theta-{FIRST:02}.pt"
    if sha(start) != pair["start_sha256"] or sha(source_reg) != pair["source_registration_sha256"]:
        raise ValueError("Start differs from the paired df run")
    frozen = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=campaign.FROZEN, text=True).strip()
    keep = ("start_generation", "generations", "lr", "source_lr", "epochs", "clip", "group_size", "seed", "methods",
            "score", "training", "spares", "validation", "validation_generations", "manifests", "development_sha256",
            "reserved_plan_sha256", "reserved_inputs")
    out = {k: pair[k] for k in keep}
    if (out["lr"], out["generations"], out["start_generation"]) != (PAIR_LR, LAST, FIRST):
        raise ValueError("Paired df settings changed")
    out["lr"] = LR                                             # start rate; df keeps 5e-3
    return dict(**out, paired_registration_sha256=sha(PAIR_OUT / "registration.json"), start_sha256=sha(start),
                source_registration_sha256=sha(source_reg), exploration_share=SHARE,
                step_rule=dict(start_lr=LR, target=TARGET, high=HIGH, low=LOW, down=DOWN, up=UP, lr_min=LR_MIN,
                               lr_max=LR_MAX, measure="mean over training replays of |mean log ratio| after the update"),
                exploration_stream="random.Random(f'explore:{seed}:{slot}') per stochastic replay",
                code={n: sha(SCRIPTS / n) for n in CODE}, frozen=frozen,
                criteria=("1. 12/07 user: total cost lower than the rule, development gate then each reserved month; "
                          "2. pair: generation-24 validation total at least 1 point (vs rule) below dj generation 24; "
                          "3. review against dj, df, da generation 16, CJ and CT"))


campaign.contract = contract
import group_dispatch_training as gt  # noqa: E402  (chdir to the frozen copy)
from group_dispatch_objective import TraceWriter, advantages, fit_epoch, log_ratios  # noqa: E402

ct = gt.ct
torch = gt.torch


class SparseResolver(ct.est.NoWaitPromotionResolver):
    """Sample only a SHARE of the decisions in stochastic replays; record only those."""

    def __init__(self, net, *, explore_seed, **kwargs):
        super().__init__(net, **kwargs)
        self.explore = random.Random(explore_seed)
        self.explored = 0

    def resolve(self, sim, decision, gen_by_crane):
        stochastic, collect = self.stochastic, self.collect
        go = bool(stochastic) and self.explore.random() < SHARE
        self.stochastic, self.collect = go, collect and go
        before = self.nontrivial
        try:
            return super().resolve(sim, decision, gen_by_crane)
        finally:
            if go and self.nontrivial > before:
                self.explored += 1
            self.stochastic, self.collect = stochastic, collect


def replay(folder, model, info, manifests, rng, horizon, explore_seed):
    """gt.replay with the sparse resolver; greedy (rng None) runs are the plain frozen policy."""
    folder.mkdir(parents=True, exist_ok=True)
    ct.smf.install(ct.mcr)
    ct.smf.registry.clear()
    trace = folder / "actions.gz"
    tmp = trace.with_suffix(".partial")
    with gzip.open(tmp, "wb", compresslevel=1) if rng is not None else nullcontext(None) as stream:
        writer = TraceWriter(stream) if rng is not None else None

        def factory(net, **kwargs):
            resolver = SparseResolver(net, explore_seed=explore_seed, **kwargs)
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
            if writer.count != result["resolver"].explored:
                raise ValueError("Not every explored dispatch was recorded")
    if writer is not None:
        tmp.replace(trace)
    return dict(**ct.est.pls.costs(folder), choices=writer.count if writer else None,
                nontrivial=result["resolver"].nontrivial, complete=result["complete"],
                seconds=time.monotonic() - start,
                unfinished_trucks=sum(r["finish"] is None for r in result["trucks"]),
                unfinished_ships=sum(r["finish"] is None for r in result["ships"]),
                manifest=read(info)["sha256"], model=sha(model), sampling_seed=rng,
                trace_sha256=sha(trace) if writer else None)


def model_at(g):
    return SOURCE_ROOT / ARM / f"theta-{FIRST:02}.pt" if g == FIRST else campaign.ROOT / ARM / f"theta-{g:02}.pt"


def job(g, seed, slot, cfg):
    folder = campaign.ROOT / ARM / f"g{g:02}" / str(seed) / str(slot)
    checkpoint = model_at(g)
    if seed == 0:
        dev = ct.est.setting(False)
        info, manifests, horizon, expected = dev["test"], dev["manifests"], dev["horizon"], cfg["development_sha256"]
    else:
        manifests = ES_INPUTS / str(seed)
        info, horizon, expected = manifests / "input.json", ct.est.pls.HORIZON, cfg["manifests"][str(seed)]
    if read(info)["sha256"] != expected:
        raise ValueError("Unregistered input")
    rng = None if slot < 0 else cfg["seed"] + seed * 1000 + slot
    receipt = folder / "receipt.json"
    if receipt.exists():
        row = read(receipt)
        if (row["model"] != sha(checkpoint) or row["manifest"] != expected or row["sampling_seed"] != rng
                or row["registration"] != sha(campaign.REG)
                or (rng is not None and row["trace_sha256"] != sha(folder / "actions.gz"))):
            raise ValueError(f"Stale rollout: {receipt}")
        return
    row = replay(folder, checkpoint, info, manifests, rng, horizon, f"explore:{seed}:{slot}")
    save(receipt, dict(**row, registration=sha(campaign.REG)))


def learning_rate(g):
    if g == FIRST:
        return LR
    return read(campaign.OUT / ARM / f"g{g - 1:02}.json")["next_lr"]


def behaviour_change(model, episodes, device):
    net = ct.est.restore(model, device=device)[0]
    values = []
    with torch.no_grad():
        for path, count, _ in episodes:
            values.append(abs(sum(chunk.double().sum().item() for chunk in log_ratios(net, path)) / count))
    return sum(values) / len(values)


def next_rate(lr, change):
    lr = lr * DOWN if change > HIGH else lr * UP if change < LOW else lr
    return min(LR_MAX, max(LR_MIN, lr))


def update(model, target, episodes, cfg, device, lr):
    net, _, template = ct.est.restore(model, device=device)
    params = ct.est.policy_params(net)
    optimizer = torch.optim.Adam(params, lr=lr)
    if "group_optimizer" not in template:
        raise ValueError("No Adam state to continue")
    optimizer.load_state_dict(template["group_optimizer"])
    for group in optimizer.param_groups:
        group["lr"] = lr                                       # the saved state carries the previous rate
    stats = [fit_epoch(net, optimizer, episodes, ARM, cfg["clip"], check_behavior=(epoch == 0))
             for epoch in range(cfg["epochs"])]
    template.update(state_dict={k: v.detach().cpu() for k, v in net.state_dict().items()}, arm=ARM,
                    group_optimizer=optimizer.state_dict(), group_stats=stats, registration=sha(campaign.REG),
                    parent_sha256=sha(model))
    temp = target.with_suffix(".partial")
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(template, temp)
    temp.replace(target)
    return stats, optimizer.param_groups[0]["lr"]


def fit(g, cfg):
    directory = campaign.ROOT / ARM
    episodes, summaries = [], []
    current, target = model_at(g), model_at(g + 1)
    model_hash, registry = sha(current), sha(campaign.REG)
    for seed in cfg["training"][g - FIRST]:
        folders = [directory / f"g{g:02}" / str(seed) / str(i) for i in range(cfg["group_size"])]
        rows = [read(f / "receipt.json") for f in folders]
        costs = [r["weighted"] for r in rows]
        for i, (row, f, adv) in enumerate(zip(rows, folders, advantages(costs), strict=True)):
            trace = f / "actions.gz"
            if (row["model"] != model_hash or row["registration"] != registry
                    or row["manifest"] != cfg["manifests"][str(seed)] or row["trace_sha256"] != sha(trace)
                    or row["sampling_seed"] != cfg["seed"] + seed * 1000 + i):
                raise ValueError(f"Incompatible training trace: {f}")
            episodes.append((trace, row["choices"], adv))
        summaries.append(dict(seed=seed, low=min(costs), high=max(costs),
                              unfinished=sum(not r["complete"] for r in rows),
                              decisions=sum(r["choices"] for r in rows),
                              nontrivial=sum(r["nontrivial"] for r in rows)))
    device = gt.device_for("train", "cuda" if torch.cuda.is_available() else "cpu")
    start = time.monotonic()
    lr = learning_rate(g)
    stats, used = update(current, target, episodes, cfg, device, lr)
    if abs(used - lr) > 1e-12:
        raise ValueError("Learning rate not applied")
    change = behaviour_change(target, episodes, device)
    save(campaign.OUT / ARM / f"g{g:02}.json", dict(generation=g, groups=summaries, epochs=stats, lr=lr,
                                                    behaviour_change=change, next_lr=next_rate(lr, change),
                                                    model_sha256=sha(target), parent_sha256=model_hash,
                                                    registration=registry, device=device,
                                                    seconds=time.monotonic() - start))


def train(workers, updater):
    cfg = campaign.verified()
    for g in range(FIRST, LAST + 1):
        receipt = campaign.OUT / ARM / f"g{g:02}.json"
        if g < LAST and receipt.exists():
            r = read(receipt)
            if (r["model_sha256"] != sha(model_at(g + 1)) or r["parent_sha256"] != sha(model_at(g))
                    or r["registration"] != sha(campaign.REG)):
                raise ValueError("Invalid saved generation")
            continue
        jobs = [(s, -1) for s in cfg["validation"]] if g in cfg["validation_generations"] else []
        jobs += ([(s, i) for s in cfg["training"][g - FIRST] for i in range(-1, cfg["group_size"])] if g < LAST
                 else [(0, -1)])

        def run(pair):
            seed, slot = pair
            path = campaign.ROOT / ARM / "logs" / f"{g}-{seed}-{slot}.log"
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("a", encoding="utf8") as log:
                subprocess.run([sys.executable, "-X", "utf8", str(SELF), "job", str(g), str(seed), str(slot)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(run, jobs))
        print(f"generation {g}: {len(jobs)} replays done", flush=True)
        if g == FIRST:
            for seed in cfg["validation"]:
                mine = read(campaign.ROOT / ARM / f"g{FIRST:02}" / str(seed) / "-1/receipt.json")
                theirs = read(SOURCE_ROOT / ARM / f"g{FIRST:02}" / str(seed) / "-1/receipt.json")
                if mine["weighted"] != theirs["weighted"]:
                    raise ValueError(f"Generation-16 replay differs from da on {seed}")
        if g < LAST:
            subprocess.run([updater, "-X", "utf8", str(SELF), "fit", str(g)], check=True)
            stats = read(receipt)
            print(f"generation {g}: updated, lr {stats['lr']:.5f}, behaviour change {stats['behaviour_change']:.4f}, "
                  f"next lr {stats['next_lr']:.5f}, explored {[x['decisions'] for x in stats['groups']]}, "
                  f"grad norms {[round(e['grad_norm'], 4) for e in stats['epochs']]}", flush=True)
    development()
    reserved()
    summarize()
    print("all done", flush=True)


def total(paths):
    return sum(read(p)["weighted"] for p in paths)


def development():
    cfg = campaign.verified()
    rule_v = total([ES_OUT / "runs" / f"{s}-rule.json" for s in cfg["validation"]])
    validation = {g: 100 * (total([campaign.ROOT / ARM / f"g{g:02}" / str(s) / "-1/receipt.json"
                                   for s in cfg["validation"]]) / rule_v - 1) for g in cfg["validation_generations"]}
    pair_paths = [TWIN_ROOT / ARM / f"g{LAST:02}" / str(s) / "-1/receipt.json" for s in cfg["validation"]]
    pair_pct = 100 * (total(pair_paths) / rule_v - 1) if all(p.exists() for p in pair_paths) else None
    row = read(campaign.ROOT / ARM / f"g{LAST:02}/0/-1/receipt.json")
    refs = dict(rule=read(ct.CJ["out"] / "evaluation/rule.json"), cj=read(ct.CJ["out"] / "evaluation/es.json"),
                ct=read(ct.OUT / "evaluation/es.json"), da16=read(SOURCE_ROOT / ARM / f"g{FIRST:02}/0/-1/receipt.json"))
    for name, root in (("df24", PAIR_ROOT), ("dj24", TWIN_ROOT)):
        path = root / ARM / f"g{LAST:02}/0/-1/receipt.json"
        if path.exists():
            refs[name] = read(path)
    vs = {}
    for name, base in refs.items():
        if (row["trucks"], row["ships"]) != (base["trucks"], base["ships"]):
            raise ValueError("Development workload mismatch")
        d = gt.deltas(row, base)
        vs[name] = dict(**d, lower_cost=bool(row["complete"] and base["complete"] and d["cost_pct"] < 0),
                        complete=bool(row["complete"] and base["complete"]))
    save(campaign.OUT / ARM / "development.json", dict(
        validation_vs_rule_pct=validation, dj24_validation_vs_rule_pct=pair_pct, development=row, development_vs=vs,
        pair_effect=None if pair_pct is None else dict(threshold_vs_rule_pct=pair_pct - MARGIN,
                                                       passed=validation[LAST] <= pair_pct - MARGIN),
        gate=dict(total_cost_lower_than_rule=vs["rule"]["lower_cost"])))


def reserved():
    dev = read(campaign.OUT / ARM / "development.json")
    if not dev["gate"]["total_cost_lower_than_rule"]:
        save(campaign.OUT / ARM / "reserved.json", dict(stage="not opened", reason="development total cost not lower than the rule"))
        return
    cfg = campaign.verified()
    model = model_at(LAST)
    rows = {}
    for month in read(ct.OUT / "final-months.json")["months"]:
        folder = ct.rr.ROOT / "months" / str(month)
        info = read(folder / "input.json")
        refs = {name: read(ct.OUT / "final" / f"{month}-{name}.json") for name in ("rule", "cj", "ct")}
        expected = cfg["reserved_inputs"][str(month)]
        if expected != info["sha256"] or any(r["input_sha256"] != expected for r in refs.values()):
            raise ValueError("Reserved comparison inputs changed")
        receipt = campaign.OUT / ARM / "reserved" / f"{month}.json"
        if not receipt.exists():
            ct.smf.install(ct.mcr)
            ct.smf.registry.clear()
            out = campaign.ROOT / ARM / "reserved" / str(month)
            limits = ct.jes.rule_limit(ct.ROOT / "final-runs" / f"{month}-rule/progress.json")
            result, stopped = ct.jes.replay(limits, "trained", info_path=folder / "input.json", manifest_dir=folder,
                                            folder=out, checkpoint=model, stochastic=False,
                                            horizon=len(info["days"]) * ct.jes.DAY_S,
                                            resolver_factory=ct.est.NoWaitPromotionResolver, inference_device="cpu")
            row = dict(month=month, model_sha256=sha(model), input_sha256=expected, registration=sha(campaign.REG),
                       complete=bool(result and result["complete"]), stopped=stopped or None)
            if not stopped:
                travel = ct.jes.exit_travel(folder / info["path"])
                row.update(ct.jes.ledger(out, travel))
                row["capped"] = ct.rr.capped_ledger(out, travel)
            save(receipt, row)
        row = read(receipt)
        verdict = ct.rr.verdict(row, refs["rule"])
        ok = not row.get("stopped")

        def versus(path):
            other = read(path) if path.exists() else None
            if not (ok and other and not other.get("stopped")):
                return None
            return row["capped"]["weighted"] / other["capped"]["weighted"] - 1
        rows[str(month)] = dict(
            total_cost_lower=ok and verdict["verdict"] != "failed guard"
            and row["capped"]["weighted"] < refs["rule"]["capped"]["weighted"],
            vs_rule_total=None if not ok else row["capped"]["weighted"] / refs["rule"]["capped"]["weighted"] - 1,
            vs_cj_total=None if not ok else row["capped"]["weighted"] / refs["cj"]["capped"]["weighted"] - 1,
            vs_ct_total=None if not ok else row["capped"]["weighted"] / refs["ct"]["capped"]["weighted"] - 1,
            vs_da16_total=versus(SOURCE_OUT / ARM / "reserved" / f"{month}.json"),
            vs_df24_total=versus(PAIR_OUT / ARM / "reserved" / f"{month}.json"),
            vs_dj24_total=versus(TWIN_OUT / ARM / "reserved" / f"{month}.json"),
            d_rule=verdict, truck=None if not ok else row["capped"]["turn_min_per_truck"],
            ship=None if not ok else row["capped"]["ship_h_per_ship"],
            unfinished=None if not ok else (row["unfinished_trucks"], row["unfinished_ships"]))
    hits = sum(v["total_cost_lower"] for v in rows.values())
    save(campaign.OUT / ARM / "reserved.json", dict(stage="evaluated", months=rows, final=(
        "lower than the rule" if hits == 3 else "partly" if hits == 2 else "not shown")))


def summarize():
    out = {}
    for name in ("development.json", "reserved.json"):
        path = campaign.OUT / ARM / name
        if path.exists():
            out[name.split(".")[0]] = read(path)
    out["generations"] = [read(p) for p in sorted((campaign.OUT / ARM).glob("g[0-9][0-9].json"))]
    save(campaign.OUT / "summary.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["register", "status", "train", "job", "fit", "reserved", "summarize"])
    parser.add_argument("numbers", type=int, nargs="*")
    parser.add_argument("--workers", type=int, default=8)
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
        print(json.dumps(dict(generations=len(list((campaign.OUT / ARM).glob("g[0-9][0-9].json"))))))
    elif args.command == "train":
        train(args.workers, args.update_python)
    elif args.command == "job":
        job(*args.numbers, read(campaign.REG))
    elif args.command == "fit":
        fit(*args.numbers, campaign.verified())
    elif args.command == "reserved":
        reserved()
        summarize()
    else:
        summarize()
