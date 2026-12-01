"""Pilot design for joint truck and vessel improvement. Run directly to audit stored ES candidates."""
import json
from statistics import mean

import vessel_constrained_ranking as prior


def joint_rank_key(candidate, rule, inputs):
    """Both ratios use the same jobs and ship calls as the rule. Lower is better."""
    changes = []
    for field in ("truck_minutes", "ship_minutes"):
        observed = sum(candidate[s][field] for s in inputs)
        reference = sum(rule[s][field] for s in inputs)
        changes.append(observed / reference - 1)
    return max(changes), sum(candidate[s]["weighted"] for s in inputs)


def audit():
    plan = json.loads((prior.ES / "inputs.json").read_bytes())["training"]
    checks = []
    for generation, inputs in enumerate(plan):
        rule = {s: prior.load(s, "rule") for s in inputs}
        candidates = {
            n: {s: prior.load(s, f"g{generation:02d}-{n}") for s in inputs}
            for n in prior.NAMES
        }
        for s in inputs:
            reference = rule[s]
            if not reference["complete"] or reference["truck_minutes"] <= 0 or reference["ship_minutes"] <= 0:
                raise ValueError(f"Unusable rule reference for input {s}")
            for records in candidates.values():
                run = records[s]
                if run["complete"] and (run["trucks"], run["ships"]) != (reference["trucks"], reference["ships"]):
                    raise ValueError(f"Different completed workload on input {s}")
        for held in inputs:
            choosing = [s for s in inputs if s != held]
            valid = [n for n in prior.NAMES if all(candidates[n][s]["complete"] for s in choosing)]
            by_cost = min(valid, key=lambda n: (sum(candidates[n][s]["weighted"] for s in choosing), n))
            by_joint = min(valid, key=lambda n: (*joint_rank_key(candidates[n], rule, choosing), n))
            result = {}
            baseline = rule[held]
            for label, name in (("cost", by_cost), ("joint", by_joint)):
                c = candidates[name][held]
                if not (baseline["complete"] and c["complete"] and
                        (c["trucks"], c["ships"]) == (baseline["trucks"], baseline["ships"])):
                    raise ValueError(f"Cannot report completed-fleet averages for {generation}/{held}/{name}")
                truck = (c["truck_minutes"] - baseline["truck_minutes"]) / baseline["trucks"]
                vessel = (c["ship_minutes"] - baseline["ship_minutes"]) / baseline["ships"] / 60
                result[label] = dict(name=name, truck_minutes=truck, vessel_hours=vessel, both=truck < 0 and vessel < 0)
            checks.append(result)
    summary = {}
    for label in ("cost", "joint"):
        rows = [check[label] for check in checks]
        summary[label] = dict(both=sum(r["both"] for r in rows), truck_minutes=mean(r["truck_minutes"] for r in rows),
                              vessel_hours=mean(r["vessel_hours"] for r in rows))
    return dict(checks=len(checks), changed=sum(c["cost"]["name"] != c["joint"]["name"] for c in checks),
                gained=sum(c["joint"]["both"] and not c["cost"]["both"] for c in checks),
                lost=sum(c["cost"]["both"] and not c["joint"]["both"] for c in checks), **summary)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
