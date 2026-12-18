"""Recompute every number that the evolution-strategy rewrite of the v7 manuscript adds (YR-332-cq, 2026-12-10).

Reads only committed records under outputs/reports, except two optional counts that need the local run
ledgers under build/ (trucks capped at 24 h in months E-G, decisions per three-day schedule); those are
written as null when the ledgers are absent.

    python scripts/paper/v7_es_manuscript_numbers.py   ->  docs/paper/v7/es-manuscript-numbers.json
"""
import glob
import gzip
import itertools
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
R = REPO / "outputs/reports"
OUT = REPO / "docs/paper/v7/es-manuscript-numbers.json"
VALIDATION = (9924921, 9923372)
GENERATIONS = (0, 4, 8, 12, 16)
MONTHS_ABC = ("12304301", "12404401", "12504501")
MONTHS_EFG = ("13505501", "13805801", "14006001")
WEIGHT = 67


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pct(x):
    return round(100 * x, 4)


def validation_curves():
    """Pooled cost of the two validation schedules relative to SPT, by generation (Fig. 7)."""
    ct_sum = read(R / "yr332_ship_margin_es/summary.json")["validation"]
    es_main = read(R / "yr332_es_training/summary.json")["validation"]
    group = {arm: read(R / f"yr332_{arm}16/summary.json")["development"]["validation"] for arm in ("gspo", "grpo")}
    rows = {}
    for g in GENERATIONS:
        es = {s: read(R / f"yr332_ship_margin_es/runs/{s}-final-{g:02}.json") for s in VALIDATION}
        es_total = sum(es[s]["weighted"] for s in VALIDATION)
        rule_total = es_total / (1 + ct_sum[str(g)]["ct_vs_rule"])
        row = dict(es_main=pct(es_main[str(g)]["vs_rule"]), es_vessel_input=pct(es_total / rule_total - 1))
        for arm, val in group.items():
            by_seed = {v["seed"]: v["vs_es"]["cost_pct"] for v in val[str(g)]}
            total = sum(es[s]["weighted"] * (1 + by_seed[s] / 100) for s in VALIDATION)
            row[arm] = pct(total / rule_total - 1)
        rows[g] = row
    return rows


def development_month():
    es = read(R / "yr332_es_training/summary.json")["test_month"]["costs"]
    rule = es["rule"]

    def row(r):
        return dict(truck_min=r["truck_minutes"] / r["trucks"], vessel_h=r["ship_minutes"] / r["ships"] / 60,
                    cost_pct=pct(r["weighted"] / rule["weighted"] - 1))
    out = dict(spt=row(rule), imitation=row(es["start"]), es_main=row(es["es"]))
    out.update(trucks=rule["trucks"], ships=rule["ships"])  # item 75: scenario size (Table 3 caption)
    spt24 = read(R / "yr332_unguarded_spt/comparison.json")["arms"]["SF_SPT"]
    out["spt_24min_promotion"] = dict(truck_min=spt24["truck_minutes"], vessel_h=spt24["ship_hours"],
                                      cost_pct=pct(spt24["weighted_minutes"] / rule["weighted"] - 1))
    ct = read(R / "yr332_ship_margin_es/summary.json")
    d = ct["development_month"]["ct"]
    out["es_vessel_input"] = dict(truck_min=d["truck_min_per_truck"], vessel_h=d["ship_h_per_ship"],
                                  cost_pct=pct(d["vs_rule"]))
    out["shared_start_of_marked_runs"] = dict(cost_pct=pct(ct["check"]["weighted"] / ct["check"]["rule_weighted"] - 1))
    for arm in ("gspo", "grpo"):
        r = read(R / f"yr332_{arm}16/summary.json")["development"]["development"]
        out[arm] = row(r)
    rep = read(R / "yr332_es_replication/r1/summary.json")["development_month"]["rep"]
    out["es_second_seed"] = dict(truck_min=rep["truck_min_per_truck"], vessel_h=rep["ship_h_per_ship"],
                                 cost_pct=pct(rep["vs_rule"]))
    return out


def months_abc():
    rows = {}
    for m in MONTHS_ABC:
        rule, es = (read(R / f"yr332_confirmation/runs/{m}-{a}.json") for a in ("rule", "es"))
        saved = rule["truck_minutes"] - es["truck_minutes"]
        added = es["ship_minutes"] - rule["ship_minutes"]
        rows[m] = dict(trucks=rule["trucks"], ships=rule["ships"],
                       cost_pct=pct((es["truck_minutes"] + WEIGHT * es["ship_minutes"])
                                    / (rule["truck_minutes"] + WEIGHT * rule["ship_minutes"]) - 1),
                       truck_minutes_saved=saved, vessel_minutes_added=added, break_even_weight=saved / added,
                       # item 75: per-policy means of Table 4 (truck min/visit, vessel h/call)
                       spt=dict(truck_min=rule["truck_minutes"] / rule["trucks"],
                                vessel_h=rule["ship_minutes"] / rule["ships"] / 60),
                       es=dict(truck_min=es["truck_minutes"] / es["trucks"],
                               vessel_h=es["ship_minutes"] / es["ships"] / 60))
    rows["total"] = dict(trucks=sum(rows[m]["trucks"] for m in MONTHS_ABC),
                         ships=sum(rows[m]["ships"] for m in MONTHS_ABC))
    return rows


def months_efg():
    ct = read(R / "yr332_ship_margin_es/summary.json")["reserved_months"]["months"]
    group = {arm: read(R / f"yr332_{arm}16/summary.json")["reserved"]["months"] for arm in ("gspo", "grpo")}
    rows = {}
    for m in MONTHS_EFG:
        rule = read(R / f"yr332_ship_margin_es/final/{m}-rule.json")
        cj, vi = ct[m]["cj_vs_rule"], ct[m]["ct_vs_rule"]
        rows[m] = dict(trucks=rule["trucks"], ships=rule["ships"],
                       es_main=dict(cost_pct=pct(cj["month_weighted_relative"]), days_lower=cj["days_lower"],
                                    truck_min=cj["turn_min_per_truck"], vessel_h=cj["ship_h_per_ship"]),
                       es_vessel_input=dict(cost_pct=pct(vi["month_weighted_relative"]), days_lower=vi["days_lower"]),
                       **{arm: dict(cost_pct=pct(group[arm][m]["vs_rule_total"]),
                                    days_lower=group[arm][m]["d_rule"]["days_lower"]) for arm in group})
        capped = {}
        folders = {arm: REPO / f"build/yr332_joint_turnaround/ship-margin-es/final-runs/{m}-{arm}" for arm in ("rule", "cj", "ct")}
        folders.update({arm: REPO / f"build/yr332_joint_turnaround/{arm}16/{arm}/reserved/{m}" for arm in ("gspo", "grpo")})
        for arm, folder in folders.items():
            if (folder / "trucks.jsonl.gz").exists():
                trucks = sum(1 for x in gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8")
                             if json.loads(x)["seconds"] > 86400)
                ships = sum(1 for x in read(folder / "ships.json") if x["seconds"] > 72 * 3600)
                capped[arm] = dict(trucks_over_24h=trucks, ships_over_72h=ships)
        rows[m]["capped"] = capped or None
    rows["total"] = dict(trucks=sum(rows[m]["trucks"] for m in MONTHS_EFG),
                         ships=sum(rows[m]["ships"] for m in MONTHS_EFG))  # item 75: Table 5 caption
    return rows


def ppo_rows():
    """Item 75: the two earlier PPO policies on the development scenario (Table 3), cost at the same weight vs SPT."""
    rule = read(R / "yr332_es_training/summary.json")["test_month"]["costs"]["rule"]
    out = {}
    for name, path in (("ppo_30min", "yr332_gate_age_curve/flat/evaluation/retrained/result.json"),
                       ("ppo_1h", "yr332_one_hour_flat/evaluation/retrained/result.json")):
        w = read(R / path)["windows"]["all"]
        weighted = w["truck_minutes"] * w["trucks"] + WEIGHT * w["ship_hours"] * 60 * w["ships"]
        out[name] = dict(source=f"outputs/reports/{path}", trucks=w["trucks"], ships=w["ships"],
                         truck_min=w["truck_minutes"], vessel_h=w["ship_hours"],
                         cost_pct=pct(weighted / rule["weighted"] - 1))
    return out


def month_d():
    ref = read(R / "yr332_es_replication/r1/reference.json")["12804801"]
    plan = read(R / "yr332_block_capacity/summary.json")["12804801"]["plan"]
    return dict(es_main=pct(ref["cj_vs_rule"]["month_weighted_relative"]), es_second_seed=pct(ref["rep_vs_rule"]["month_weighted_relative"]),
                days_lower_main=ref["cj_vs_rule"]["days_lower"], days_lower_second=ref["rep_vs_rule"]["days_lower"],
                # item 188: conclusion 'vessel time rose in every scenario' and 'D-G plan every block within 90%'
                truck_min_main=ref["cj_vs_rule"]["turn_min_per_truck"], vessel_h_main=ref["cj_vs_rule"]["ship_h_per_ship"],
                planned_peak_share=plan["top_share"], planned_peak_block=plan["top_block"])


def diagnosis():
    out = {}
    for arm in ("gspo", "grpo"):
        ck = read(R / f"yr332_direction_extension/checkpoints-{arm}.json")["_reference"]
        part = read(R / f"yr332_direction_extension/part-a-{arm}.json")
        out[arm] = dict(distance=ck["learned_distance"], es_distance=ck["es_distance"],
                        extension={k: dict(distance=v["distance"], vs_rule_pct=v["vs_rule_pct"])
                                   for k, v in part["rows"].items()})
    base = read(R / "yr332_input_baseline/summary.json")["variants"]
    out["ppo_direction_agreement"] = {k: v["agreement"] for k, v in base.items()}
    fr = read(R / "yr332_future_resample/summary.json")["pairs"]
    out["future_resample_pairs"] = len(fr)
    out["future_resample_predictor"] = sum(p["predictor"] for p in fr) / len(fr)
    agree = [float((a > 0) == (b > 0)) for p in fr for a, b in itertools.combinations(p["futures"], 2)]
    out["two_futures_agree"] = sum(agree) / len(agree)
    receipts = glob.glob(str(REPO / "build/yr332_joint_turnaround/gspo16/gspo/g00/*/[0-9]*/receipt.json"))
    choices = [read(f)["choices"] for f in receipts]
    out["decisions_per_three_day_schedule"] = dict(n=len(choices), mean=sum(choices) / len(choices),
                                                   low=min(choices), high=max(choices)) if choices else None
    return out


def behaviour():
    cj = read(R / "yr332_contested_choice/summary.json")["policies"]["cj"]
    keep = ("steps", "policy_vessel", "rule_vessel")
    return dict(all={k: cj["all"][k] for k in keep},
                by_load={k: {x: v[x] for x in keep} for k, v in cj["by_load"].items() if k != "None"},
                by_queue={k: {x: v[x] for x in keep} for k, v in cj.get("by_queue", {}).items()})


def single_decision_ripple():
    """Changing one SPT decision (247 paired branches, YR-332 rule headroom): how far the change spreads."""
    s = read(R / "yr332_rule_headroom/effect-duration.json")["summary"]["all"]
    return dict(pairs=s["pairs"], trucks_changed_median=s["trucks_changed_median"],
                trucks_after_decision_median=s["trucks_after_decision_median"],
                last_truck_change_h_median=round(s["last_truck_change_h"]["median"], 2))


def demand_groups():
    """Weighted cost change by daily truck demand in scenarios A-C (added 2026-12-10 user review).

    Run-result day keys are 0-based. The judge scored keys 2-29 (days 3-30); the registration named days
    2-29 (keys 1-28). Both are reported; the manuscript tables use the judged window.
    Item 75 (Table 6): calls per group and trained-minus-SPT means, pooled within the group (each visit or
    call weighs equally; visits by gate-entry day, calls by scheduled start day as in the run ledgers).
    """
    out = {}
    for name, window in (("judged_keys_2_29", range(2, 30)), ("registered_keys_1_28", range(1, 29))):
        es_cost, rule_cost, days = {}, {}, {}
        sums = {}
        for m in MONTHS_ABC:
            es, rule = (read(R / f"yr332_confirmation/runs/{m}-{a}.json")["days"] for a in ("es", "rule"))
            for k in window:
                load = rule[str(k)]["trucks"]
                es_cost[load] = es_cost.get(load, 0) + es[str(k)]["truck_min"] + WEIGHT * es[str(k)]["ship_min"]
                rule_cost[load] = rule_cost.get(load, 0) + rule[str(k)]["truck_min"] + WEIGHT * rule[str(k)]["ship_min"]
                days[load] = days.get(load, 0) + 1
                s = sums.setdefault(load, {a: dict(trucks=0, truck_min=0, ships=0, ship_min=0) for a in ("es", "rule")})
                for a, d in (("es", es[str(k)]), ("rule", rule[str(k)])):
                    for x in s[a]:
                        s[a][x] += d[x]
        out[name] = {}
        for load in sorted(days):
            e, r = sums[load]["es"], sums[load]["rule"]
            same_calls = e["ships"] == r["ships"]
            out[name][str(load)] = dict(
                days=days[load], cost_pct=pct(es_cost[load] / rule_cost[load] - 1),
                calls=r["ships"] if same_calls else None,
                truck_min_change=e["truck_min"] / e["trucks"] - r["truck_min"] / r["trucks"],
                vessel_h_change=(e["ship_min"] / e["ships"] - r["ship_min"] / r["ships"]) / 60
                if same_calls and r["ships"] else None)
    return out


# ---------------------------------------------------------------- added for review items 18-40 (2026-12-13)
def vessel_handling_vs_plan():
    """Item 18: realized vessel handling time against the planned duration (moves x cadence), scenarios A-C.

    Needs the local ledgers under build/; null when absent.
    """
    base = REPO / "build/yr332_joint_turnaround/confirmation"
    if not (base / f"{MONTHS_ABC[0]}/month.json.gz").exists():
        return None
    out, rates = {}, []
    for m in MONTHS_ABC:
        doc = json.load(gzip.open(base / f"{m}/month.json.gz", "rt", encoding="utf8"))
        streams = {}
        for rows in doc["vessels_by_day"].values():
            for r in rows:
                streams.setdefault(r["ship"], []).append(r)
        out[m] = {}
        for arm in ("rule", "es"):
            ships = read(base / f"runs/{m}-{arm}/ships.json")
            planned = [max(r["moves"] * r["cadence_s"] for r in streams[s["ship"]]) for s in ships]
            ratio = sorted(s["seconds"] / p for s, p in zip(ships, planned))
            out[m][arm] = dict(calls=len(ships), mean_h=sum(s["seconds"] for s in ships) / len(ships) / 3600,
                               planned_mean_h=sum(planned) / len(planned) / 3600, median_ratio=ratio[len(ratio) // 2])
            if arm == "rule":
                for s in ships:
                    for r, finish in zip(streams[s["ship"]], s["stream_finishes"]):
                        rates.append(r["moves"] / ((finish - r["start_s"]) / 3600))
    rates.sort()
    out["spt_quay_crane_moves_per_h_median"] = rates[len(rates) // 2]
    out["planned_moves_per_h"] = 3600 / doc["vessels_by_day"]["0"][0]["cadence_s"]
    return out


def pilot_agreement():
    """Item 21: perturbation-size pilot, sign agreement of mirrored-pair differences between schedules."""
    s = read(R / "yr332_policy_level_search/summary.json")
    out = {}
    for name, key in (("judged", "levels"), ("all_inputs", "levels_all_inputs")):
        for level, v in s[key].items():
            k = len(v["inputs"])
            n = len(v["differences"]) * k * (k - 1) // 2
            out[f"{name}_{level}"] = dict(inputs=k, comparisons=n, agree=round(v["same_sign_share"] * n),
                                          share=v["same_sign_share"])
    out["excluded_input_rule_complete"] = {str(i): s["base_vs_rule"][str(i)]["rule_complete"] for i in s["inputs"]}
    return out


def guide_screen():
    """Items 22 and 37: one-day rule screen conditions and midnight censoring at 15,000 orders."""
    ev = R / "yr332_classical_eval/evaluation"
    rules = ("fcfs_arrival", "spt", "nearest", "vessel_fcfs", "vessel_nearest", "unidirectional", "distance_wait")
    out = {}
    for load in (3500, 7500, 15000):
        docs = {r: json.load(gzip.open(ev / f"{r}-0-{load}.json.gz", "rt", encoding="utf8")) for r in rules}
        meta = docs["spt"]["probe"]["metadata"]
        out[str(load)] = dict(day_seed=docs["spt"]["seed"],
                              initial_occupancy=meta["initial_containers"] / (meta["blocks"] * 1440),
                              not_admitted={r: load - d["result"]["admitted"] for r, d in docs.items()},
                              censored={r: d["result"]["n_censored"] for r, d in docs.items()},
                              admitted={r: d["result"]["admitted"] for r, d in docs.items()})
    return out


def pretraining():
    """Item 27: start network and decisions used for rule imitation."""
    im = read(R / "yr332_policy_level_search/imitation.json")
    return dict(start=im["start"], train_decisions=im["train_steps"], validation_decisions=im["validation_steps"],
                epochs=len(im["history"]) - 1, optimizer=im["optimizer"])


def training_wall_clock():
    """Item 28: wall-clock hours of the 16 main-run generations (16 parallel rollouts); needs the local log."""
    log = REPO / "build/yr332_joint_turnaround/es-training/main.log"
    if not log.exists():
        return None
    lines = log.read_text(encoding="utf-8").splitlines()
    first = next(x for x in lines if " generation 0: " in x and "runs pending" in x)[:8]
    last = next(x for x in lines if " generation 15: center vs rule" in x)[:8]

    def sec(t):
        h, m, s = map(int, t.split(":"))
        return 3600 * h + 60 * m + s
    return dict(start=first, end=last, hours=(sec(last) - sec(first)) / 3600, parallel_rollouts=16)


def sampled_arm():
    """Item 31: sampling from the trained policy in A-C, and the over-capacity block in C."""
    s = read(R / "yr332_confirmation/summary.json")["months"]
    out = {}
    for m in MONTHS_ABC:
        v = s[m]["sampled_vs_rule"]
        out[m] = dict(cost_pct=pct(v["month_weighted_relative"]), days_lower=v["days_lower"],
                      window_days=v["window_days"], max_daily_ratio=s[m]["stop_rule"]["es-sampled"]["max_ratio"])
    sa, ru = (read(R / f"yr332_confirmation/runs/12504501-{a}.json")["days"] for a in ("es-sampled", "rule"))
    ratio = {int(k): sa[k]["turn_min"] / ru[k]["turn_min"] for k in sorted(ru, key=int) if ru[k]["turn_min"]}
    cap = read(R / "yr332_block_capacity/summary.json")["12504501"]
    out["c_daily_turn_ratio_by_key"] = {str(k): round(v, 3) for k, v in ratio.items()}
    out["c_block_plan"] = dict(block=cap["plan"]["top_block"], planned_peak=cap["plan"]["top_stock"],
                               planned_peak_day_0based=cap["plan"]["top_day"], share=cap["plan"]["top_share"])
    out["c_block_runs"] = cap["runs"]
    return out


def break_even_all():
    """Item 34: truck-minutes saved per added vessel-minute, all seven scenarios (E-G on the capped ledgers)."""
    abc = months_abc()
    out = {m: abc[m]["break_even_weight"] for m in MONTHS_ABC}
    rd = {a: read(R / f"yr332_es_replication/r1/final/12804801-{a}.json") for a in ("rule", "cj")}
    out["12804801"] = ((rd["rule"]["truck_minutes"] - rd["cj"]["truck_minutes"])
                       / (rd["cj"]["ship_minutes"] - rd["rule"]["ship_minutes"]))
    for m in MONTHS_EFG:
        rule, cj = (read(R / f"yr332_ship_margin_es/final/{m}-{a}.json")["capped"] for a in ("rule", "cj"))
        out[m] = (rule["truck_minutes"] - cj["truck_minutes"]) / (cj["ship_minutes"] - rule["ship_minutes"])
    return out


def efg_uncapped():
    """Item 35: E-G cost change without the registered 24 h / 72 h caps."""
    out = {}
    for m in MONTHS_EFG:
        led = {a: read(R / f"yr332_ship_margin_es/final/{m}-{a}.json") for a in ("rule", "cj", "ct")}
        out[m] = {a: dict(uncapped_pct=pct(led[a]["weighted"] / led["rule"]["weighted"] - 1),
                          capped_pct=pct(led[a]["capped"]["weighted"] / led["rule"]["capped"]["weighted"] - 1))
                  for a in ("cj", "ct")}
    return out


def es_noise_scale():
    """Item 36: gradient noise scale of the evolution strategy, generations 0-3 pooled (YR-332-de)."""
    d = read(R / "yr332_direction_extension/noise/es.json")
    return dict(pooled_0_3_runs=d["pooled_0_3"]["noise_scale_runs"], runs_per_generation=96)


# ---------------------------------------------------------------- added for comparison items 47-49 (2026-12-13, YR-332-dp)
def scenario_statistics():
    """Items 47-49: the seven held-out scenarios as paired replications of the main run (cj) against SPT.

    Cost changes are 30-day weighted cost relative to SPT: A-C from the confirmation ledgers, D from the
    replication reference, E-G on the registered capped ledgers and, separately, uncapped. The interval is a
    paired-t 95% interval over scenarios; the sign and Wilcoxon signed-rank p-values are exact and two-sided.
    Scenario variation only: the second seed's shift from the main run is reported where both were evaluated.
    """
    from scipy import stats
    abc, d, efg, unc, dev = months_abc(), month_d(), months_efg(), efg_uncapped(), development_month()
    capped = ([abc[m]["cost_pct"] for m in MONTHS_ABC] + [d["es_main"]]
              + [efg[m]["es_main"]["cost_pct"] for m in MONTHS_EFG])
    uncapped = capped[:4] + [unc[m]["cj"]["uncapped_pct"] for m in MONTHS_EFG]

    def summary(values):
        n = len(values)
        mean = sum(values) / n
        sd = (sum((v - mean) ** 2 for v in values) / (n - 1)) ** 0.5
        half = float(stats.t.ppf(0.975, n - 1)) * sd / n ** 0.5
        lower = sum(v < 0 for v in values)
        return dict(n=n, values_pct=values, mean_pct=mean, sd_pct_points=sd, ci95_pct=[mean - half, mean + half],
                    lower_than_spt=lower, sign_p_two_sided=float(stats.binomtest(lower, n, 0.5).pvalue),
                    wilcoxon_p_two_sided=float(stats.wilcoxon(values, alternative="two-sided", method="exact").pvalue))
    return dict(order=list(MONTHS_ABC) + ["12804801"] + list(MONTHS_EFG),
                seven_capped_efg=summary(capped), seven_uncapped_efg=summary(uncapped),
                registered_abc=summary(capped[:3]),
                second_seed_minus_main_pct_points=dict(
                    development=dev["es_second_seed"]["cost_pct"] - dev["es_main"]["cost_pct"],
                    d_12804801=d["es_second_seed"] - d["es_main"]))


def seven_time_changes():
    """Item 241: truck and vessel time changes of the main run against SPT in the seven held-out scenarios.

    Same sources and order as the cost changes of scenario_statistics (E-G on the registered capped ledgers).
    Truck in minutes per visit, vessel in hours per call; the means back the abstract and Sec. 4.2.
    """
    abc, d, efg = months_abc(), month_d(), months_efg()
    truck = ([abc[m]["es"]["truck_min"] - abc[m]["spt"]["truck_min"] for m in MONTHS_ABC] + [d["truck_min_main"]]
             + [efg[m]["es_main"]["truck_min"] for m in MONTHS_EFG])
    vessel = ([abc[m]["es"]["vessel_h"] - abc[m]["spt"]["vessel_h"] for m in MONTHS_ABC] + [d["vessel_h_main"]]
              + [efg[m]["es_main"]["vessel_h"] for m in MONTHS_EFG])
    return dict(order=list(MONTHS_ABC) + ["12804801"] + list(MONTHS_EFG),
                truck_min_change=truck, vessel_h_change=vessel,
                mean_truck_min_change=sum(truck) / len(truck), mean_vessel_h_change=sum(vessel) / len(vessel),
                truck_fell_in_all=all(x < 0 for x in truck), vessel_rose_in_all=all(x > 0 for x in vessel))


def other_rules():
    """YR-332-dr (2026-12-13): six other classical rules without the 24-minute promotion, 30-day replays.

    Development scenario (Sec. 2.4 of the restructured manuscript) and reserved scenarios A-C (best other rule).
    Null until outputs/reports/yr332_other_rules_30day/summary.json exists.
    """
    path = R / "yr332_other_rules_30day/summary.json"
    if not path.exists():
        return None
    s = read(path)
    out = {}
    for scenario, entry in s["scenarios"].items():
        rules = {r: (None if v is None else dict(cost_pct=pct(v["cost_vs_spt"]), truck_min=v["truck_min_per_visit"],
                                                  vessel_h=v["ship_h_per_call"], complete=v["complete"],
                                                  unfinished_trucks=v["unfinished_trucks"],
                                                  unfinished_ships=v["unfinished_ships"], days_lower=v["days_lower"],
                                                  max_daily_ratio=v["max_daily_ratio"],
                                                  stop_first_key=v["stop_condition_first_key"],
                                                  by_load=None if not v.get("by_load") else
                                                  {k: dict(days=g["days"], cost_pct=pct(g["cost_vs_spt"]),
                                                           truck_min=g["truck_min_per_visit_minus_spt"],
                                                           vessel_h=g["ship_h_per_call_minus_spt"])
                                                   for k, g in v["by_load"].items()}))
                 for r, v in entry["rules"].items()}
        row = dict(spt=entry["spt"], rules=rules)
        if "control_reproduces_stored_spt" in entry:
            row["control_reproduces_stored_spt"] = entry["control_reproduces_stored_spt"]
        if "trained_vs_spt" in entry:
            row["trained_vs_spt_pct"] = pct(entry["trained_vs_spt"])
            row["rules_below_spt_pct"] = {r: pct(x) for r, x in entry["rules_below_spt"].items()}
        if entry.get("best_other_rule"):
            b = entry["best_other_rule"]
            row["best_other_rule"] = dict(rule=b["rule"], cost_pct=pct(b["cost_vs_spt"]),
                                          trained_vs_best_pct=pct(b["trained_vs_best"]))
        out[scenario] = row
    return out


# ---------------------------------------------------------------- added for fix item 134 (2026-12-16)
def job_type_change_abc():
    """Item 134, 그림 5 막대 끝 값: trained policy minus SPT by job type, scenarios A-C pooled.

    Trucks by flow (GATE_IN drop-off, GATE_OUT pickup), minutes per visit. Vessels per call from the scheduled
    start to the last quay finish of each work type (as in scripts/v7/es_reference_replay.py); a call with both
    discharge and loading counts in both. Needs the local ledgers under build/; null when absent.
    """
    base = REPO / "build/yr332_joint_turnaround/confirmation"
    if not (base / f"{MONTHS_ABC[0]}/month.json.gz").exists():
        return None
    kinds = (("drop_off", "GATE_IN"), ("pickup", "GATE_OUT"), ("discharge", "DISCHARGE"), ("loading", "LOAD"))
    acc = {arm: {k: [0, 0.0] for _, k in kinds} for arm in ("rule", "es")}
    moves = dict(DISCHARGE=0, LOAD=0)
    for m in MONTHS_ABC:
        doc = json.load(gzip.open(base / f"{m}/month.json.gz", "rt", encoding="utf8"))
        streams = {}
        for rows in doc["vessels_by_day"].values():
            for r in rows:
                streams.setdefault(r["ship"], []).append(r)
        for arm in ("rule", "es"):
            folder = base / f"runs/{m}-{arm}"
            truck_min = 0.0
            for line in gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8"):
                t = json.loads(line)
                acc[arm][t["flow"]][0] += 1
                acc[arm][t["flow"]][1] += t["seconds"] / 60
                truck_min += t["seconds"] / 60
            ships = read(folder / "ships.json")
            stored = read(R / f"yr332_confirmation/runs/{m}-{arm}.json")  # the ledger must be the committed run
            assert math.isclose(truck_min, stored["truck_minutes"], rel_tol=1e-9)
            assert math.isclose(sum(s["seconds"] for s in ships) / 60, stored["ship_minutes"], rel_tol=1e-9)
            for s in ships:
                last = {}
                for r, finish in zip(streams[s["ship"]], s["stream_finishes"]):
                    last[r["work"]] = max(last.get(r["work"], finish), finish)
                    if arm == "rule":
                        moves[r["work"]] += r["moves"]
                assert max(last.values()) == s["finish"]
                for work, finish in last.items():
                    acc[arm][work][0] += 1
                    acc[arm][work][1] += (finish - s["start"]) / 3600
    out = {}
    for name, k in kinds:
        (n, rule_sum), (n_es, es_sum) = acc["rule"][k], acc["es"][k]
        assert n == n_es
        if k.startswith("GATE"):
            out[name] = dict(visits=n, spt_min=rule_sum / n, es_min=es_sum / n, change_min=(es_sum - rule_sum) / n)
        else:
            out[name] = dict(calls=n, moves=moves[k], spt_h=rule_sum / n, es_h=es_sum / n,
                             change_h=(es_sum - rule_sum) / n)
    return out


def imitation_agreement():
    """Item 134, 4.1: agreement with SPT's choice on the held-out decisions before and after pretraining."""
    im = read(R / "yr332_policy_level_search/imitation.json")
    return dict(before_pct=pct(im["history"][0]["validation_agreement"]),
                after_pct=pct(im["history"][-1]["validation_agreement"]),
                epochs=im["history"][-1]["epoch"], validation_decisions=im["validation_steps"])


def es_vs_imitation_abc():
    """Item 134, 4.2: weighted cost of the trained policy relative to the imitation policy ('start'), A-C."""
    out = {}
    for m in MONTHS_ABC:
        start, es = (read(R / f"yr332_confirmation/runs/{m}-{a}.json") for a in ("start", "es"))
        out[m] = pct((es["truck_minutes"] + WEIGHT * es["ship_minutes"])
                     / (start["truck_minutes"] + WEIGHT * start["ship_minutes"]) - 1)
    out["saving_range_pct"] = sorted(-out[m] for m in MONTHS_ABC)
    return out


def faster_truck_days_abc():
    """Item 134, 표 5 '트럭이 빠른 날': judged days (keys 2-29) with a lower daily mean truck turn time than SPT."""
    s = read(R / "yr332_confirmation/summary.json")["months"]
    out = {}
    for m in MONTHS_ABC:
        v = s[m]["es_vs_rule"]
        es, rule = (read(R / f"yr332_confirmation/runs/{m}-{a}.json")["days"] for a in ("es", "rule"))
        recount = sum(es[str(k)]["turn_min"] / es[str(k)]["trucks"] < rule[str(k)]["turn_min"] / rule[str(k)]["trucks"]
                      for k in range(2, 30))
        assert recount == v["days_lower"] and v["window_days"] == 28
        out[m] = dict(days_lower=v["days_lower"], window_days=v["window_days"])
    return out


def contested_share():
    """Item 134, 4.5 '약 3분의 1': decisions offering both a vessel and a truck job, development scenario (cj)."""
    run = read(R / "yr332_contested_choice/cj-run.json")
    return dict(contested_decisions=run["contested_steps"], decisions=run["steps"],
                share=run["contested_steps"] / run["steps"])


def weekly_blocks_abc():
    """Item 134, 4.5 '7일 구간 12개': weighted cost in successive seven-day blocks of the judged days (keys 2-29)."""
    rows = {}
    for m in MONTHS_ABC:
        es, rule = (read(R / f"yr332_confirmation/runs/{m}-{a}.json")["days"] for a in ("es", "rule"))
        rows[m] = []
        for first in range(2, 30, 7):
            keys = [str(k) for k in range(first, first + 7)]
            e = sum(es[k]["truck_min"] + WEIGHT * es[k]["ship_min"] for k in keys)
            r = sum(rule[k]["truck_min"] + WEIGHT * rule[k]["ship_min"] for k in keys)
            rows[m].append(pct(e / r - 1))
    values = [v for m in MONTHS_ABC for v in rows[m]]
    return dict(blocks=len(values), lower_than_spt=sum(v < 0 for v in values), cost_pct=rows)


def break_even_range(be):
    """Item 148: one range for the seven scenarios (the text quotes min and max, E-G capped)."""
    lo, hi = min(be, key=be.get), max(be, key=be.get)
    return dict(min=be[lo], max=be[hi], scenario_min=lo, scenario_max=hi, scenarios=len(be))


def main():
    be = break_even_all()
    numbers = dict(validation_vs_spt_pct=validation_curves(), development_month=development_month(),
                   months_abc=months_abc(), month_d_12804801=month_d(), months_efg=months_efg(),
                   diagnosis=diagnosis(), contested_choice_cj=behaviour(),
                   single_decision_ripple=single_decision_ripple(), demand_groups_abc=demand_groups(),
                   vessel_handling_vs_plan=vessel_handling_vs_plan(), pilot_agreement=pilot_agreement(),
                   guide_screen=guide_screen(), pretraining=pretraining(), training_wall_clock=training_wall_clock(),
                   sampled_arm=sampled_arm(), break_even=be, efg_uncapped=efg_uncapped(),
                   es_noise_scale=es_noise_scale(), scenario_statistics=scenario_statistics(),
                   seven_time_changes=seven_time_changes(),
                   other_rules=other_rules(), ppo_rows=ppo_rows(),
                   job_type_change_abc=job_type_change_abc(), imitation_agreement=imitation_agreement(),
                   es_vs_imitation_abc=es_vs_imitation_abc(), faster_truck_days_abc=faster_truck_days_abc(),
                   contested_share=contested_share(), weekly_blocks_abc=weekly_blocks_abc(),
                   break_even_range=break_even_range(be))
    OUT.write_text(json.dumps(numbers, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
