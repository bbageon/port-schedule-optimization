"""Replay only the same months and stopping rule already used by the ES comparator."""
import after_ship_margin as campaign
import ship_margin_es as ct
from after_ship_margin import read, save, sha


def paired_months(arm, model, cfg, development):
    if not (development["both_shorter"] and read(ct.OUT / "development-gate.json")["both_shorter"]):
        return dict(stage="not opened", reason="both methods must pass the development gate against SPT")
    months = read(ct.OUT / "final-months.json")["months"]
    rows = {}
    for month in months:
        folder = ct.rr.ROOT / "months" / str(month)
        info = read(folder / "input.json")
        refs = {name: read(ct.OUT / "final" / f"{month}-{name}.json") for name in ("rule", "ct")}
        expected = cfg["reserved_inputs"][str(month)]
        if (expected != info["sha256"] or any(r["input_sha256"] != expected for r in refs.values())
                or refs["ct"]["model_sha256"] != sha(ct.ROOT / "models/theta-16.pt")):
            raise ValueError("Reserved comparison inputs changed")
        receipt = campaign.OUT / arm / "reserved" / f"{month}.json"
        if receipt.exists():
            row = read(receipt)
            if (row["registration"] != sha(campaign.REG) or row["model_sha256"] != sha(model)
                    or row["input_sha256"] != expected):
                raise ValueError("Stale reserved comparison")
        else:
            ct.smf.install(ct.mcr)
            ct.smf.registry.clear()
            out = campaign.ROOT / arm / "reserved" / str(month)
            limits = ct.jes.rule_limit(ct.ROOT / "final-runs" / f"{month}-rule/progress.json")
            result, stopped = ct.jes.replay(limits, "trained", info_path=folder / "input.json",
                    manifest_dir=folder, folder=out, checkpoint=model, stochastic=False,
                    horizon=len(info["days"])*ct.jes.DAY_S, resolver_factory=ct.est.NoWaitPromotionResolver,
                    inference_device="cpu")
            row = dict(month=month, model_sha256=sha(model), input_sha256=expected,
                       registration=sha(campaign.REG), complete=bool(result and result["complete"]),
                       stopped=stopped or None)
            if not stopped:
                travel = ct.jes.exit_travel(folder / info["path"])
                row.update(ct.jes.ledger(out, travel))
                row["capped"] = ct.rr.capped_ledger(out, travel)
            save(receipt, row)
        rule, es = refs["rule"], refs["ct"]
        complete = all(r["complete"] for r in (row, rule, es))
        rows[month] = dict(complete=complete, vs_rule=ct.rr.verdict(row, rule),
                           vs_es=ct.cfj.compare(row["capped"], es["capped"]) if complete else None)
    return dict(stage="evaluated", months=rows, purpose="paired comparison on ES reserved months")
