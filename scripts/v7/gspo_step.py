"""YR-332-df: GSPO continued from its generation 16 with only the learning rate raised to 5e-3, 8 more generations.

Same rollout, update objective and judgement as YR-332-da (gspo16.py). The generation-16 weights and Adam state come
from da; the saved Adam state carries lr 3e-4, so the learning rate is set again after loading (moments kept).
Training schedules for generations 16..23 are the 28 ES candidate three-day inputs that passed the rule screen and were
never used (candidate order, three per generation, four spares). Run from the frozen copy ../yr332-flat-fa00b1f9
(PYTHONPATH=src), like gspo16.py.

  register | status | train [--workers N] [--update-python P] | job <gen> <seed> <slot> | fit <gen> | reserved | summarize
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import after_ship_margin as campaign  # noqa: E402

SELF = Path(__file__).resolve()
SCRIPTS = SELF.parent
ARM = "gspo"
FIRST, LAST, PER = 16, 24, 3
LR = 0.005
VALIDATE = (16, 20, 24)
MARGIN = 1.0
SOURCE_OUT = campaign.REPO / "outputs/reports/yr332_gspo16"
SOURCE_ROOT = campaign.CACHE / "gspo16"
ES_OUT = campaign.REPO / "outputs/reports/yr332_es_training"
ES_INPUTS = campaign.CACHE / "es-training/inputs"
campaign.ROOT = campaign.CACHE / "gspo-step"
campaign.OUT = campaign.REPO / "outputs/reports/yr332_gspo_step"
campaign.REG = campaign.OUT / "registration.json"
read, save, sha = campaign.read, campaign.save, campaign.sha
CODE = ("gspo_step.py", "group_dispatch_objective.py", "group_dispatch_training.py", "after_ship_margin.py",
        "ship_margin_es.py", "ship_margin_feature.py", "es_training.py", "policy_level_search.py",
        "joint_es_training.py", "replication_reevaluation.py", "confirmation_judgment.py")


def schedules():
    seeds = read(ES_OUT / "seeds.json")["candidates"]
    plan = read(ES_OUT / "inputs.json")
    used = {s for g in plan["training"] for s in g} | set(plan["validation"]) | set(plan["rule_unfinished"])
    fresh = [s for s in seeds if s not in used]
    n = (LAST - FIRST) * PER
    return [fresh[PER * i:PER * (i + 1)] for i in range(LAST - FIRST)], fresh[n:], plan["validation"]


def contract():
    source_reg = SOURCE_OUT / "registration.json"
    last = read(SOURCE_OUT / ARM / f"g{FIRST - 1:02}.json")
    start = SOURCE_ROOT / ARM / f"theta-{FIRST:02}.pt"
    if sha(start) != last["model_sha256"] or last["registration"] != sha(source_reg):
        raise ValueError("Generation-16 GSPO model does not match its record")
    training, spares, validation = schedules()
    seeds = [s for g in training for s in g] + validation
    if not all(read(ES_OUT / "runs" / f"{s}-rule.json")["complete"] for s in seeds):
        raise ValueError("An input did not pass the rule screen")
    src = read(source_reg)
    frozen = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=campaign.FROZEN, text=True).strip()
    dev = read(campaign.FROZEN / "outputs/reports/yr332_joint_turnaround/test-input.json")
    plan_path = campaign.REPO / "outputs/reports/yr332_replication_reevaluation/months.json"
    months = read(plan_path)
    month_inputs = campaign.CACHE / "replication-reevaluation/months"
    return dict(source_registration_sha256=sha(source_reg), start_sha256=sha(start), start_generation=FIRST,
                generations=LAST, lr=LR, source_lr=src["lr"], epochs=src["epochs"], clip=src["clip"],
                group_size=src["group_size"], seed=src["seed"], methods=[ARM], score=src["score"],
                training=training, spares=spares, validation=validation, validation_generations=list(VALIDATE),
                manifests={str(s): read(ES_INPUTS / str(s) / "input.json")["sha256"] for s in seeds},
                code={n: sha(SCRIPTS / n) for n in CODE}, frozen=frozen, development_sha256=dev["sha256"],
                reserved_plan_sha256=sha(plan_path), reserved_inputs={
                    str(m): read(month_inputs / str(m) / "input.json")["sha256"] for m in months["judged"] + months["spares"]},
                criteria=("1. 12/07 user: total cost lower than the rule, development gate then each reserved month; "
                          "2. review against da generation 16, CJ and CT; 3. step effect: generation-24 validation total "
                          "at least 1 point (vs rule) below da generation 16"))


campaign.contract = contract
import group_dispatch_training as gt  # noqa: E402  (chdir to the frozen copy; ROOT/OUT bound to this campaign)
from group_dispatch_objective import advantages, fit_epoch  # noqa: E402

ct = gt.ct
torch = gt.torch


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
    row = gt.replay(folder, checkpoint, info, manifests, rng, horizon)
    save(receipt, dict(**row, registration=sha(campaign.REG)))


def update(model, target, episodes, cfg, device):
    net, _, template = ct.est.restore(model, device=device)
    params = ct.est.policy_params(net)
    optimizer = torch.optim.Adam(params, lr=cfg["lr"])
    if "group_optimizer" not in template:
        raise ValueError("No Adam state to continue")
    optimizer.load_state_dict(template["group_optimizer"])
    for group in optimizer.param_groups:
        group["lr"] = cfg["lr"]                                # the saved state carries the old 3e-4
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
                              unfinished=sum(not r["complete"] for r in rows), decisions=sum(r["choices"] for r in rows)))
    device = gt.device_for("train", "cuda" if torch.cuda.is_available() else "cpu")
    start = time.monotonic()
    stats, lr = update(current, target, episodes, cfg, device)
    save(campaign.OUT / ARM / f"g{g:02}.json", dict(generation=g, groups=summaries, epochs=stats, lr=lr,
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
            print(f"generation {g}: updated, lr {stats['lr']}, grad norms "
                  f"{[round(e['grad_norm'], 4) for e in stats['epochs']]}", flush=True)
    development()
    reserved()
    summarize()
    print("all done", flush=True)


def total(paths):
    return sum(read(p)["weighted"] for p in paths)


def development():
    cfg = campaign.verified()
    rule_v = total([ES_OUT / "runs" / f"{s}-rule.json" for s in cfg["validation"]])
    da16_v = total([SOURCE_ROOT / ARM / f"g{FIRST:02}" / str(s) / "-1/receipt.json" for s in cfg["validation"]])
    validation = {g: 100 * (total([campaign.ROOT / ARM / f"g{g:02}" / str(s) / "-1/receipt.json"
                                   for s in cfg["validation"]]) / rule_v - 1) for g in cfg["validation_generations"]}
    da16_pct = 100 * (da16_v / rule_v - 1)
    row = read(campaign.ROOT / ARM / f"g{LAST:02}/0/-1/receipt.json")
    refs = dict(rule=read(ct.CJ["out"] / "evaluation/rule.json"), cj=read(ct.CJ["out"] / "evaluation/es.json"),
                ct=read(ct.OUT / "evaluation/es.json"), da16=read(SOURCE_ROOT / ARM / f"g{FIRST:02}/0/-1/receipt.json"))
    vs = {}
    for name, base in refs.items():
        if (row["trucks"], row["ships"]) != (base["trucks"], base["ships"]):
            raise ValueError("Development workload mismatch")
        d = gt.deltas(row, base)
        vs[name] = dict(**d, lower_cost=bool(row["complete"] and base["complete"] and d["cost_pct"] < 0),
                        complete=bool(row["complete"] and base["complete"]))
    save(campaign.OUT / ARM / "development.json", dict(
        validation_vs_rule_pct=validation, da16_validation_vs_rule_pct=da16_pct, development=row, development_vs=vs,
        step_effect=dict(threshold_vs_rule_pct=da16_pct - MARGIN,
                         passed=validation[LAST] <= da16_pct - MARGIN),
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
        da16 = SOURCE_OUT / ARM / "reserved" / f"{month}.json"
        da16_row = read(da16) if da16.exists() else None
        rows[str(month)] = dict(
            total_cost_lower=ok and verdict["verdict"] != "failed guard"
            and row["capped"]["weighted"] < refs["rule"]["capped"]["weighted"],
            vs_rule_total=None if not ok else row["capped"]["weighted"] / refs["rule"]["capped"]["weighted"] - 1,
            vs_cj_total=None if not ok else row["capped"]["weighted"] / refs["cj"]["capped"]["weighted"] - 1,
            vs_ct_total=None if not ok else row["capped"]["weighted"] / refs["ct"]["capped"]["weighted"] - 1,
            vs_da16_total=None if not (ok and da16_row and not da16_row.get("stopped"))
            else row["capped"]["weighted"] / da16_row["capped"]["weighted"] - 1,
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
    parser.add_argument("--workers", type=int, default=12)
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
