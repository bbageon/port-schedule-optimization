"""YR-332-cl stage 1: re-rank YR-332-cj's stored candidates by two criteria, choose on two inputs, check on the third.

  A  weighted total (truck minutes + 67 x ship minutes), lowest first                    (what cj trained with)
  B  ship minutes on the choosing inputs not above the rule's first, then A; the rest by their ship excess (Deb 2000)

Every generation of cj ran 32 candidates and the rule on the same three new three-day inputs. For each generation and
each held-out input, the best candidate of each criterion is chosen on the other two inputs and compared with the rule
on the held-out one (16 generations x 3 = 48 checks per criterion). Reads stored records only.
"""
import json
from pathlib import Path
import random

REPO = Path(__file__).resolve().parents[2]
ES = REPO / "outputs/reports/yr332_es_training"
OUT = REPO / "outputs/reports/yr332_vessel_constrained_ranking"
GENERATIONS, PAIRS = 16, 16
NAMES = [f"d{i:02d}-{x}" for i in range(PAIRS) for x in "pm"]
BOOT, SEED = 2000, 33210000


def load(seed, policy):
    return json.loads((ES / "runs" / f"{seed}-{policy}.json").read_text(encoding="utf8"))


def choose(cand, rule, inputs, criterion):
    weighted = {n: sum(cand[n][s]["weighted"] for s in inputs) for n in NAMES}
    if criterion == "A":
        return min(NAMES, key=lambda n: (weighted[n], n))
    limit = sum(rule[s]["ship_minutes"] for s in inputs)
    excess = {n: sum(cand[n][s]["ship_minutes"] for s in inputs) - limit for n in NAMES}
    return min(NAMES, key=lambda n: (0, weighted[n], n) if excess[n] <= 0 else (1, excess[n], n))


def summary(rows):
    n = len(rows)
    return dict(checks=n, joint_share=sum(r["joint"] for r in rows) / n,
                d_truck_min=sum(r["d_truck"] for r in rows) / n, d_ship_h=sum(r["d_ship"] for r in rows) / n,
                d_weighted_percent=100 * sum(r["d_weighted"] for r in rows) / n,
                ship_not_worse_share=sum(r["d_ship"] <= 0 for r in rows) / n,
                truck_better_share=sum(r["d_truck"] < 0 for r in rows) / n)


def main():
    plan = json.loads((ES / "inputs.json").read_text(encoding="utf8"))
    checks = {"A": [], "B": []}
    population = []
    for g in range(GENERATIONS):
        seeds = plan["training"][g]
        rule = {s: load(s, "rule") for s in seeds}
        cand = {n: {s: load(s, f"g{g:02d}-{n}") for s in seeds} for n in NAMES}
        both_all = sum(all(cand[n][s]["ship_minutes"] <= rule[s]["ship_minutes"]
                           and cand[n][s]["truck_minutes"] < rule[s]["truck_minutes"] for s in seeds) for n in NAMES)
        population.append(dict(generation=g, candidates_better_on_both_all_three_inputs=both_all,
                               candidates_ship_not_worse_on_sum=sum(sum(cand[n][s]["ship_minutes"] for s in seeds)
                                                                    <= sum(rule[s]["ship_minutes"] for s in seeds) for n in NAMES)))
        for held in range(3):
            chooser = [s for k, s in enumerate(seeds) if k != held]
            val = seeds[held]
            for criterion in ("A", "B"):
                n = choose(cand, rule, chooser, criterion)
                c, r = cand[n][val], rule[val]
                d_truck = (c["truck_minutes"] - r["truck_minutes"]) / r["trucks"]
                d_ship = (c["ship_minutes"] - r["ship_minutes"]) / r["ships"] / 60
                checks[criterion].append(dict(
                    generation=g, held_out=val, candidate=n, d_truck=d_truck, d_ship=d_ship,
                    d_weighted=(c["weighted"] - r["weighted"]) / r["weighted"], joint=d_truck < 0 and d_ship <= 0,
                    complete=c["complete"],
                    feasible_when_chosen=(sum(cand[n][s]["ship_minutes"] for s in chooser)
                                          <= sum(rule[s]["ship_minutes"] for s in chooser)) if criterion == "B" else None))
    result = {k: summary(v) for k, v in checks.items()}
    # Differences B - A with generations resampled (the three checks of a generation share candidates).
    rng = random.Random(SEED)
    boots = []
    for _ in range(BOOT):
        gens = [rng.randrange(GENERATIONS) for _ in range(GENERATIONS)]
        a = [r for g in gens for r in checks["A"] if r["generation"] == g]
        b = [r for g in gens for r in checks["B"] if r["generation"] == g]
        sa, sb = summary(a), summary(b)
        boots.append({k: sb[k] - sa[k] for k in ("joint_share", "d_truck_min", "d_ship_h", "d_weighted_percent")})
    ranges = {}
    for k in boots[0]:
        v = sorted(x[k] for x in boots)
        ranges[k] = [v[int(.025 * BOOT)], v[int(.975 * BOOT) - 1]]
    b, a = result["B"], result["A"]
    retrain = b["d_ship_h"] <= 0 and b["d_truck_min"] < 0 and b["joint_share"] > a["joint_share"]
    report = dict(definition=__doc__.strip().splitlines()[0], criteria=result, b_minus_a_95=ranges,
                  b_feasible_when_chosen=sum(r["feasible_when_chosen"] for r in checks["B"]) / len(checks["B"]),
                  population=population, decision="retrain with B" if retrain else "keep A as the final candidate",
                  checks=checks)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    for k, v in result.items():
        print(k, {x: round(y, 4) if isinstance(y, float) else y for x, y in v.items()})
    print("B - A 95%:", {k: [round(x, 4) for x in v] for k, v in ranges.items()})
    print("B feasible when chosen:", round(report["b_feasible_when_chosen"], 3))
    print("population (better on both, all three inputs):", [p["candidates_better_on_both_all_three_inputs"] for p in population])
    print("population (ship not worse on the sum):", [p["candidates_ship_not_worse_on_sum"] for p in population])
    print("decision:", report["decision"])


if __name__ == "__main__":
    main()
