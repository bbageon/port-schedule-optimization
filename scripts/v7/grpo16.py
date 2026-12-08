"""YR-332-db: GRPO for 16 generations on the ship-margin input, matched to the ship-margin ES run (YR-332-ct).

Reuses the group-dispatch campaign code (group_dispatch_training: sampled rollouts, GRPO update, validation checks)
without editing it. This runner points the campaign at its own registration, cache and report folders and checks
the CT contract on the rollout-relevant parts only (ship-margin feature module, start network, frozen copy, inputs):
ship_margin_es.py changed after CT's setup only in its month verdict code (12/07 user criteria).

Settings = the registered campaign (after_ship_margin.contract): 16 generations, CT's 3 schedules per generation x
32 sampled replays, Adam 3e-4, 2 epochs, clip 0.02, sampling seed 332120700, score truck + 67 x ship, CT's 48
training schedules and 2 validation inputs, CT's start network. Judgement (12/07 user criteria): 1. total cost lower
than the rule, first on the development month (gate), then on each reserved month; 2. review against CJ and CT.
Run with the frozen copy ../yr332-flat-fa00b1f9 as the working directory (PYTHONPATH=src).

  register | status | train [--workers N] [--update-python P] | reserved | summarize
  job <gen> <seed> <slot> | fit <gen>                         single steps of train
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import after_ship_margin as campaign  # noqa: E402

SELF = Path(__file__).resolve()
SCRIPTS = SELF.parent
ARM = "grpo"
campaign.ROOT = campaign.CACHE / "grpo16"
campaign.OUT = campaign.REPO / "outputs/reports/yr332_grpo16"
campaign.REG = campaign.OUT / "registration.json"
read, save, sha = campaign.read, campaign.save, campaign.sha


def contract():
    setup, plan = read(campaign.CT / "setup.json"), read(campaign.CT / "inputs.json")
    training, validation = plan["training"], plan["validation"]
    seeds = [s for group in training for s in group] + validation
    if (len(training) != 16 or any(len(g) != 3 for g in training) or len(validation) != 2
            or len(set(seeds)) != 50 or (training, validation) != (setup["training"], setup["validation"])):
        raise ValueError("CT training and validation manifest mismatch")
    start = sha(campaign.BASE / "models" / setup["start"])
    code = {name: sha(SCRIPTS / name) for name in (
        "grpo16.py", "after_ship_margin.py", "group_dispatch_training.py", "group_dispatch_objective.py",
        "ship_margin_es.py", "ship_margin_feature.py", "es_training.py", "policy_level_search.py",
        "after_bp_planned_times.py", "joint_es_training.py", "replication_reevaluation.py", "confirmation_judgment.py")}
    frozen = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=campaign.FROZEN, text=True).strip()
    if start != setup["start_sha256"] or frozen != setup["frozen"] or code["ship_margin_feature.py"] != setup["feature_sha256"]:
        raise ValueError("CT rollout implementation or start network changed")
    dev = read(campaign.FROZEN / "outputs/reports/yr332_joint_turnaround/test-input.json")
    plan_path = campaign.REPO / "outputs/reports/yr332_replication_reevaluation/months.json"
    reserved = read(plan_path)
    month_inputs = campaign.CACHE / "replication-reevaluation/months"
    return dict(start_sha256=start, frozen=frozen, code=code, ct_script_sha256_at_setup=setup["script_sha256"],
                training=training, validation=validation,
                manifests={str(s): read(campaign.BASE / "inputs" / str(s) / "input.json")["sha256"] for s in seeds},
                development_sha256=dev["sha256"], generations=16, group_size=32, centers_per_generation=3,
                lr=0.0003, epochs=2, clip=0.02, reference_kl=0, seed=332120700, methods=[ARM],
                score="truck_minutes + 67 * ship_minutes", validation_generations=list(campaign.VALIDATE),
                reserved_plan_sha256=sha(plan_path), reserved_inputs={str(m): read(month_inputs / str(m) /
                    "input.json")["sha256"] for m in reserved["judged"] + reserved["spares"]},
                criteria=("12/07 user: 1. total cost lower than the rule (development gate, then each reserved "
                          "month); 2. review against CJ and CT"))


campaign.contract = contract
import group_dispatch_training as gt  # noqa: E402  (binds the patched ROOT/OUT; chdir to the frozen copy)

ct = gt.ct


def train(workers, updater):
    cfg = campaign.verified()
    directory = campaign.ROOT / ARM
    for g in range(cfg["generations"] + 1):
        receipt = campaign.OUT / ARM / f"g{g:02}.json"
        if receipt.exists():
            r = read(receipt)
            if (r["model_sha256"] != sha(gt.model_at(directory, g + 1)) or r["parent_sha256"] != sha(gt.model_at(directory, g))
                    or r["registration"] != sha(campaign.REG)):
                raise ValueError("Invalid saved generation")
            continue
        jobs = [(s, -1) for s in cfg["validation"]] if g in cfg["validation_generations"] else []
        jobs += ([(s, i) for s in cfg["training"][g] for i in range(-1, cfg["group_size"])] if g < cfg["generations"]
                 else [(0, -1)])

        def run(pair):
            seed, slot = pair
            path = directory / "logs" / f"{g}-{seed}-{slot}.log"
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("a", encoding="utf8") as log:
                subprocess.run([sys.executable, "-X", "utf8", str(SELF), "job", str(g), str(seed), str(slot)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(run, jobs))
        print(f"generation {g}: {len(jobs)} replays done", flush=True)
        if g == 0:
            for seed in cfg["validation"]:
                row = read(directory / "g00" / str(seed) / "-1/receipt.json")
                base = read(ct.OUT / "runs" / f"{seed}-final-00.json")
                if row["complete"] != base["complete"] or any(abs(v) > 1e-7 for v in gt.deltas(row, base).values()):
                    raise ValueError(f"Greedy start mismatch on {seed}")
        if g < cfg["generations"]:
            subprocess.run([updater, "-X", "utf8", str(SELF), "fit", str(g)], check=True)
            stats = read(campaign.OUT / ARM / f"g{g:02}.json")
            print(f"generation {g}: updated, grad norms {[round(e['grad_norm'], 4) for e in stats['epochs']]}", flush=True)
    development()
    reserved()
    summarize()
    print("all done", flush=True)


def development():
    cfg = campaign.verified()
    validation = {}
    for g in cfg["validation_generations"]:
        validation[g] = []
        for seed in cfg["validation"]:
            row = read(campaign.ROOT / ARM / f"g{g:02}" / str(seed) / "-1/receipt.json")
            es = read(ct.OUT / "runs" / f"{seed}-final-{g:02}.json")
            validation[g].append(dict(seed=seed, vs_es=gt.deltas(row, es), complete=row["complete"] and es["complete"]))
    row = read(campaign.ROOT / ARM / "g16/0/-1/receipt.json")
    refs = dict(rule=read(ct.CJ["out"] / "evaluation/rule.json"), cj=read(ct.CJ["out"] / "evaluation/es.json"),
                ct=read(ct.OUT / "evaluation/es.json"))
    vs = {}
    for name, base in refs.items():
        if (row["trucks"], row["ships"]) != (base["trucks"], base["ships"]):
            raise ValueError("Development workload mismatch")
        d = gt.deltas(row, base)
        vs[name] = dict(**d, lower_cost=bool(row["complete"] and base["complete"] and d["cost_pct"] < 0),
                        complete=bool(row["complete"] and base["complete"]))
    save(campaign.OUT / ARM / "development.json", dict(validation=validation, development=row, development_vs=vs,
                                                       gate=dict(total_cost_lower_than_rule=vs["rule"]["lower_cost"])))


def reserved():
    """Criterion 1 on each reserved month (opened only if the development gate passed)."""
    dev = read(campaign.OUT / ARM / "development.json")
    if not dev["gate"]["total_cost_lower_than_rule"]:
        save(campaign.OUT / ARM / "reserved.json", dict(stage="not opened", reason="development total cost not lower than the rule"))
        return
    cfg = campaign.verified()
    model = gt.model_at(campaign.ROOT / ARM, cfg["generations"])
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
        rows[str(month)] = dict(
            total_cost_lower=ok and verdict["verdict"] != "failed guard"
            and row["capped"]["weighted"] < refs["rule"]["capped"]["weighted"],
            vs_rule_total=None if not ok else row["capped"]["weighted"] / refs["rule"]["capped"]["weighted"] - 1,
            vs_cj_total=None if not ok else row["capped"]["weighted"] / refs["cj"]["capped"]["weighted"] - 1,
            vs_ct_total=None if not ok else row["capped"]["weighted"] / refs["ct"]["capped"]["weighted"] - 1,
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
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--update-python", default=sys.executable)
    args = parser.parse_args()
    gt.torch.set_num_threads(1)
    if args.command == "register":
        if campaign.REG.exists():
            campaign.verified()
        else:
            save(campaign.REG, contract())
        print(sha(campaign.REG))
    elif args.command == "status":
        campaign.verified()
        print(json.dumps(dict(predecessor_complete=True, generations=len(list((campaign.OUT / ARM).glob("g[0-9][0-9].json"))))))
    elif args.command == "train":
        train(args.workers, args.update_python)
    elif args.command == "job":
        gt.job(ARM, *args.numbers, read(campaign.REG))
    elif args.command == "fit":
        gt.fit(ARM, *args.numbers, campaign.verified())
    elif args.command == "reserved":
        reserved()
        summarize()
    else:
        summarize()
