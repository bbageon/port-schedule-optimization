"""Read-only decomposition of the completed flat (no promotion) run and its two baselines."""
from collections import Counter, defaultdict
import gzip
from itertools import islice
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from joint_turnaround_train import decode
from short_window_samples import anchors_from
from value_stability import restore
from yard_rl.v7.crane.actor_critic import pack_states
from yard_rl.v7.stage.seed_bundle import file_sha256


REPORTS = Path("outputs/reports")
CACHE = Path("build/yr332_joint_turnaround")
FLAT = REPORTS / "yr332_gate_age_curve/flat"
BP = REPORTS / "yr332_short_window"
EVAL = {"flat": FLAT / "evaluation/retrained", "bp": BP / "evaluation/retrained",
        "classic": REPORTS / "yr332_unguarded_spt/evaluation"}
N_PER_ROLLOUT = 4096


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def matched_month():
    reference = None
    rows, ships, fingerprints = {}, {}, {}
    for name, folder in EVAL.items():
        result = read(folder / "result.json")
        counts = result["windows"]["all"]
        assert not counts["unfinished_ships"] and not counts["unfinished_trucks"]
        with gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8") as stream:
            ts = {r["job"]: r for r in map(json.loads, stream)}
        ss = {r["ship"]: r for r in read(folder / "ships.json")}
        assert len(ts) == counts["trucks"] and len(ss) == counts["ships"]
        cohort = (result["manifest_sha256"], {k: (v["day"], v["flow"], v["gate"], v["block"]) for k, v in ts.items()},
                  {k: (v["start"], v["day"]) for k, v in ss.items()})
        if reference is not None and cohort != reference:
            raise ValueError(f"Different matched cohort in {name}")
        reference = cohort
        ordered = [ts[k] for k in sorted(ts)]
        times = np.array([[r["gate"], r["block"], r["start"], r["finish"]] for r in ordered])
        rows[name] = np.diff(times, axis=1) / 60
        assert np.all(rows[name] >= 0)
        ships[name] = np.array([(ss[k]["finish"] - ss[k]["start"]) / 3600 for k in sorted(ss)])
        assert math.isclose(rows[name].sum(axis=1).mean(), counts["truck_minutes"])
        assert math.isclose(ships[name].mean(), counts["ship_hours"])
        fingerprints[name] = {f: file_sha256(folder/f) for f in ("result.json", "trucks.jsonl.gz", "ships.json")}
    flows = np.array([v["flow"] for v in ordered])
    days = np.array([v["day"] for v in ordered])
    comparisons = {}
    for baseline in ("bp", "classic"):
        delta = rows["flat"] - rows[baseline]
        ship_delta = ships["flat"] - ships[baseline]
        gap = {"ship_hours_per_call": ship_delta.mean(), "ships_faster": int((ship_delta < 0).sum()),
               "ships": len(ship_delta), "ship_weighted_minutes": ship_delta.sum() * 60 * 67,
               "days_truck_faster": sum(int(delta[days == day].sum() < 0) for day in np.unique(days))}
        for group in ("GATE_IN", "GATE_OUT", "all"):
            mask = np.ones(len(flows), dtype=bool) if group == "all" else flows == group
            part = delta[mask]
            total = part.sum(axis=1)
            gap[group] = dict(n=len(part), gate_to_block=part[:, 0].mean(), block_wait=part[:, 1].mean(),
                              service=part[:, 2].mean(), turnaround=total.mean(), total_minutes=total.sum(),
                              faster=int((total < -1e-7).sum()), slower=int((total > 1e-7).sum()),
                              minutes_saved_if_faster=-total[total < -1e-7].mean(),
                              extra_minutes_if_slower=total[total > 1e-7].mean(),
                              median_diff=float(np.median(total)), day_contributions={
                                  int(day): total[days[mask] == day].sum() for day in np.unique(days)})
        comparisons[baseline] = gap
    info = read(REPORTS / "yr332_joint_turnaround/test-input.json")
    manifest = CACHE / info["path"]
    assert file_sha256(manifest) == info["sha256"] == reference[0]
    with gzip.open(manifest, "rt", encoding="utf8") as stream:
        schedule = json.load(stream)["vessels_by_day"]
    directions = defaultdict(set)
    for day in schedule.values():
        for row in day:
            directions[row["ship"]].add(row["work"])
    ids = sorted(ss)
    assert set(ids) == directions.keys()
    by_work = {}
    for work in sorted({tuple(sorted(v)) for v in directions.values()}):
        mask = [directions[k] == set(work) for k in ids]
        by_work["+".join(work)] = dict(n=sum(mask), **{name: values[mask].mean() for name, values in ships.items()})
    return dict(comparisons=comparisons, inputs=fingerprints, manifest=reference[0], ship_hours_by_work=by_work)


def before_training():
    pairs = []
    for i in range(4):
        tag = f"wave-0-{i}"
        bp, flat = [read(d / f"runs/{tag}.json") for d in (BP, FLAT)]
        configs = [read(CACHE / group / tag / "configuration.json") for group in ("short-window", "gate-age/flat")]
        assert all(configs[0][k] == configs[1][k] for k in ("manifest_sha256", "checkpoint_sha256", "seed"))
        assert bp["sampling_seed"] == flat["sampling_seed"] and bp["checkpoint_sha256"] == flat["checkpoint_sha256"]
        assert flat["wait_promotion"] is False
        for run in (flat, bp):
            assert run["month"]["trucks"] == 241000 and run["month"]["ships"] == 101
            assert not (run["month"]["unfinished_trucks"] or run["month"]["unfinished_ships"])
        pairs.append(dict(seed=bp["sampling_seed"], checkpoint=bp["checkpoint_sha256"],
                          manifest=configs[0]["manifest_sha256"],
                          bp={k: bp["month"][k] for k in ("truck_minutes", "ship_hours")},
                          flat={k: flat["month"][k] for k in ("truck_minutes", "ship_hours")}))
    return dict(pairs=pairs, means={k: {m: mean(r[k][m] for r in pairs) for m in ("truck_minutes", "ship_hours")}
                                   for k in ("bp", "flat")})


def groups(features):
    vessel = features[:, 0] == 1
    truck = ~vessel
    inbound = truck & (features[:, 9] == 1)
    outbound = truck & ~inbound
    age, duration = features[:, 2], features[:, 5]
    overdue = truck & (age >= 0.4)
    subsets = []
    if vessel.any() and overdue.any():
        subsets.append("vessel_and_promoted_truck")
    if inbound.any() and outbound.any() and not vessel.any():
        subsets.append("both_truck_flows_only")
        if np.min(duration[outbound]) < np.min(duration[inbound]):
            subsets.append("outbound_strictly_shorter")
        if (outbound & overdue).any() and not (inbound & overdue).any():
            subsets.append("promotion_requires_outbound")
    if outbound.all() and overdue.any() and not overdue.all():
        subsets.append("outbound_only_both_sides_of_24")
    return subsets, vessel, inbound, outbound, overdue


@torch.no_grad()
def choices():
    # Same single-crane state and full set of feasible service choices for both final actors.
    models, checkpoints = {}, {}
    for name, path in (("bp", CACHE / "short-window"), ("flat", CACHE / "gate-age/flat")):
        checkpoint = path / "models/update-3.pt"
        checkpoints[name] = file_sha256(checkpoint)
        assert checkpoints[name] == read(EVAL[name] / "result.json")["checkpoint_sha256"]
        models[name] = restore(checkpoint)[0].eval()
    initial = read(BP / "runs/wave-0-0.json")
    start = Path(initial["checkpoint"])
    checkpoints["start"] = file_sha256(start)
    assert checkpoints["start"] == initial["checkpoint_sha256"]
    models["start"] = restore(start)[0].eval()
    counts, inputs = {}, {}
    for i in range(4):
        tag = f"wave-3-{i}"
        path = CACHE / f"gate-age/flat/{tag}/decisions.json.gz"
        inputs[tag] = file_sha256(path)
        assert inputs[tag] == read(FLAT / f"runs/{tag}.json")["decisions_sha256"]
        summary = {"sample": Counter(), "groups": {}}
        for item in islice(anchors_from(path), N_PER_ROLLOUT):
            summary["sample"]["draws"] += 1
            raw = item["sample"]
            if len(set(raw["cranes"])) != 1 or len(raw["masks"]) != 1:
                continue
            legal = raw["masks"][0]
            features = np.asarray(raw["features"])[legal]
            if len(legal) < 2 or not (features[:, 1] == 1).all():
                continue
            summary["sample"]["single_crane_service"] += 1
            # Do not infer which side of the exact 1,440 s threshold a rounded float occupied.
            if np.any((features[:, 0] == 0) & (np.abs(features[:, 2] - .4) < 1e-7)):
                summary["sample"]["threshold_ambiguous"] += 1
                continue
            subsets, vessel, inbound, outbound, overdue = groups(features)
            if not subsets:
                continue
            state = pack_states([decode(item).state])
            for name, net in models.items():
                scores = net(state)[0][0, legal]
                pick = int(scores.argmax())
                probs = scores.softmax(dim=0)
                if name == "flat" and "both_truck_flows_only" in subsets:
                    # Swap only the storage/retrieval bit of the best candidate of each flow.
                    # Recompute the entire graph since attention can change other scores too.
                    i_in = np.flatnonzero(inbound)[int(scores[inbound].argmax())]
                    i_out = np.flatnonzero(outbound)[int(scores[outbound].argmax())]
                    x = state[0].clone()
                    x[0, legal[i_in], 9], x[0, legal[i_out], 9] = 0., 1.
                    swapped = net((x, *state[1:]))[0][0, legal]
                    probe = summary.setdefault("mode_swap", Counter())
                    probe["n"] += 1
                    probe["inbound_higher_before"] += int(scores[i_in] > scores[i_out])
                    probe["original_outbound_higher_after"] += int(swapped[i_out] > swapped[i_in])
                for group in subsets:
                    stats = summary["groups"].setdefault(group, {}).setdefault(name, Counter())
                    stats["n"] += 1
                    stats["top_probability_sum"] += float(probs[pick])
                    stats["normalized_entropy_sum"] += float(torch.distributions.Categorical(probs).entropy()) / math.log(len(legal))
                    for key, flags in (("vessel", vessel), ("inbound", inbound), ("outbound", outbound),
                                       ("over_24", overdue)):
                        stats[key] += int(flags[pick])
                    stats["shortest"] += int(features[pick, 5] == min(features[:, 5]))
        assert summary["sample"]["draws"] == N_PER_ROLLOUT
        counts[tag] = summary
    total = {}
    for summary in counts.values():
        for group, by_model in summary["groups"].items():
            for name, stats in by_model.items():
                total.setdefault(group, {}).setdefault(name, Counter()).update(stats)
    return dict(per_rollout=counts, total=total, inputs=inputs, checkpoints=checkpoints)


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = dict(test_month=matched_month(), initial_model=before_training(), decisions=choices())
    out = FLAT / "cause-audit.json"
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(out)
