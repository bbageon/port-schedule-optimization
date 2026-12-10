"""YR-332-dl part 1: why GSPO and GRPO did not learn, from saved records only (no new simulation).

1. Luck, not skill: in every generation the 32 sampled replays of a group run the same policy; their cost spread is
   sampling luck. Sampled mean and greedy cost (vs the rule) per generation for GSPO (da), GRPO (db) and the
   evolution-strategy centre (ct), which compares 16 pairs of slightly different deterministic policies instead.
2. Where the luck sits: df's generation-16 replays (GSPO generation-16 policy, 3 schedules x 32) split by block scope.
3. The update: first-epoch gradient norm, the batch surrogate after the first step (epoch-2 gain) and the second-epoch
   gradient norm, for da, db, df, dj and dg.

  python scripts/v7/gspo_failure_analysis.py      writes outputs/reports/yr332_gspo_fixes/failure-analysis.json
"""
import gzip
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
B = REPO / "build/yr332_joint_turnaround"
R = REPO / "outputs/reports"
ES = R / "yr332_ship_margin_es"
OUT = R / "yr332_gspo_fixes/failure-analysis.json"
W = 67


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def luck_table():
    plan = read(ES / "inputs.json")
    rule = lambda s: read(ES / "runs" / f"{s}-rule.json")["weighted"]  # noqa: E731
    out = {}
    for arm, root in (("gspo_da", B / "gspo16" / "gspo"), ("grpo_db", B / "grpo16" / "grpo")):
        rows = []
        for g in range(16):
            G = S = best = rr = 0.
            spread = []
            for s in plan["training"][g]:
                d = root / f"g{g:02}" / str(s)
                G += read(d / "-1" / "receipt.json")["weighted"]
                w = [read(d / str(i) / "receipt.json")["weighted"] for i in range(32)]
                S += st.mean(w)
                best += min(w)
                rr += rule(s)
                spread.append(st.pstdev(w) / st.mean(w))
            rows.append(dict(generation=g, greedy_vs_rule=100 * (G / rr - 1), sampled_mean_vs_rule=100 * (S / rr - 1),
                             sampled_best_vs_rule=100 * (best / rr - 1), sampled_mean_vs_greedy=100 * (S / G - 1),
                             spread_pct=100 * st.mean(spread)))
        out[arm] = rows
    out["es_ct"] = [dict(generation=g, centre_vs_rule=100 * r["center_vs_rule"], median_vs_rule=100 * (r["median"] / r["rule"] - 1),
                         best_vs_rule=100 * (r["best"] / r["rule"] - 1))
                    for g, r in ((g, read(ES / "generations" / f"g{g:02}.json")) for g in range(16))]
    return out


def block_split():
    root = B / "gspo-step" / "gspo" / "g16"
    inputs = B / "es-training" / "inputs"
    out = {}
    for seed in ("9925088", "9976319", "9983610"):
        info = read(inputs / seed / "input.json")
        with gzip.open(inputs / seed / info["path"], "rt", encoding="utf8") as f:
            doc = json.load(f)
        block_of = {e["job_id"]: e["block"] for e in doc["schedule"]}
        order = defaultdict(list)
        for rows in doc["vessels_by_day"].values():
            for r in rows:
                order[r["ship"]].append(r["block"])
        blocks = sorted(set(block_of.values()))
        tot, tr, scope = [], defaultdict(list), defaultdict(list)
        for slot in range(32):
            d = root / seed / str(slot)
            t, share, ship_total = defaultdict(float), defaultdict(float), 0.
            with gzip.open(d / "trucks.jsonl.gz", "rt", encoding="utf8") as f:
                for line in f:
                    r = json.loads(line)
                    t[block_of[r["job"]]] += r["seconds"] / 60
            for r in read(d / "ships.json"):
                ship_total += r["seconds"] / 60
                for b in set(order[r["ship"]]):
                    share[b] += r["seconds"] / 60
            tot.append(sum(t.values()) + W * ship_total)
            for b in blocks:
                tr[b].append(t[b])
                scope[b].append(t[b] + W * share[b])
        vt = st.pvariance(tot)
        trucks = [sum(tr[b][i] for b in blocks) for i in range(32)]
        out[seed] = dict(total_spread_pct=100 * st.pstdev(tot) / st.mean(tot),
                         truck_variance_share=st.pvariance(trucks) / vt,
                         ship_variance_share=st.pvariance([tot[i] - trucks[i] for i in range(32)]) / vt,
                         block_scope_variance_ratio=st.mean(st.pvariance(scope[b]) for b in blocks) / vt,
                         block_truck_variance_ratio=st.mean(st.pvariance(tr[b]) for b in blocks) / vt, blocks=len(blocks))
    return out


def updates():
    out = {}
    for name, folder in (("da_gspo", "yr332_gspo16/gspo"), ("db_grpo", "yr332_grpo16/grpo"), ("df_gspo_5e-3", "yr332_gspo_step/gspo"),
                         ("dj_gspo_adaptive", "yr332_gspo_adaptive/gspo"), ("dg_gspo_sparse", "yr332_gspo_sparse/gspo")):
        rows = []
        for p in sorted((R / folder).glob("g[0-9][0-9].json")):
            e = read(p).get("epochs")
            if e:
                rows.append(dict(generation=int(p.stem[1:]), first_grad_norm=e[0]["grad_norm"], gain_after_first_step=e[1]["gain"],
                                 second_clipped_share=e[1]["clipped_share"], second_grad_norm=e[1]["grad_norm"]))
        out[name] = rows
    return out


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data = dict(luck=luck_table(), block_split=block_split(), updates=updates())
    OUT.write_text(json.dumps(data, indent=1) + "\n", encoding="utf8", newline="\n")
    print(OUT.relative_to(REPO).as_posix())
