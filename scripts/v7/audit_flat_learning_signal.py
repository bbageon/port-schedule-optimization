"""Recover the last update's observed 30-minute learning signal for shorter outbound work."""
import gzip
import json
import math

import numpy as np
import torch

from audit_wait_promotion_effect import CACHE, FLAT, N_PER_ROLLOUT, groups, read
from joint_turnaround_train import decode
from short_window_samples import anchors_from
from short_window_train import SCALE, WINDOW_H
from value_stability import restore
from yard_rl.v7.crane.actor_critic import pack_states
from yard_rl.v7.stage.month import DAY_S
from yard_rl.v7.stage.seed_bundle import file_sha256


ROOT = CACHE / "gate-age/flat"
SEED = 332824


def eligible(raw):
    if len(raw["masks"]) != 1 or len(set(raw["cranes"])) != 1:
        return None
    legal = raw["masks"][0]
    if len(legal) < 2:
        return None
    features = np.asarray(raw["features"])[legal]
    if np.any(features[:, 1] != 1) or np.any(features[:, 0] != 0):
        return None
    if np.any(np.abs(features[:, 2] - .4) < 1e-7):
        return None
    subsets, _, inbound, outbound, _ = groups(features)
    if "outbound_strictly_shorter" in subsets:
        return legal, features[:, 5], inbound, outbound
    return None


@torch.inference_mode()
def inspect(item, selection, models):
    legal, duration, inbound, outbound = selection
    raw = item["sample"]
    pick = legal.index(raw["choices"][0])
    state = pack_states([decode(item).state])
    before, value = models[0](state)
    after, _ = models[1](state)
    logits = before[0, legal]
    dist = torch.distributions.Categorical(logits=logits)
    lp_error = abs(float(dist.log_prob(torch.tensor(pick))) - raw["old_log_probability"])
    value_error = abs(float(value.item()) - raw["old_value"])
    if lp_error > 2e-5 or value_error > 2e-5:
        raise ValueError(f"Failed to reproduce behaviour checkpoint: {lp_error}, {value_error}")
    prob = dist.probs.double().numpy()
    after = after[0, legal]
    in_idx = np.flatnonzero(inbound)[int(logits[inbound].argmax())]
    out_idx = np.flatnonzero(outbound)[np.argmin(duration[outbound])]
    return dict(block=item["block"], time_s=item["global_observation"]["decision_time"],
                chosen=legal[pick], chosen_out=bool(outbound[pick]), chosen_probability=float(prob[pick]),
                reference_in=legal[in_idx], shortest_out=legal[out_idx],
                p_reference_in=float(prob[in_idx]), p_shortest_out=float(prob[out_idx]),
                p_in=float(prob[inbound].sum()), p_out=float(prob[outbound].sum()),
                p_out_after=float(after.softmax(0).double().numpy()[outbound].sum()),
                best_out_before=bool(outbound[int(logits.argmax())]), best_out_after=bool(outbound[int(after.argmax())]),
                observed_cost=item["cost"], predicted_cost=-SCALE * raw["old_value"],
                logp_error=lp_error, value_error=value_error)


def collect():
    previous = read(FLAT / "cause-audit.json")["decisions"]
    fit = read(FLAT / "training/fit-3.json")
    checkpoints = [ROOT / f"models/update-{i}.pt" for i in (2, 3)]
    hashes = [file_sha256(p) for p in checkpoints]
    assert hashes == [read(FLAT / f"training/fit-{i}.json")["checkpoint_sha256"] for i in (2, 3)]
    assert hashes[1] == previous["checkpoints"]["flat"]
    models = [restore(p)[0].eval() for p in checkpoints]
    rows, targets, predictions = [], [], []
    for tag in fit["tags"]:
        path = ROOT / tag / "decisions.json.gz"
        meta = read(FLAT / f"runs/{tag}.json")
        assert file_sha256(path) == meta["decisions_sha256"] == previous["inputs"][tag]
        assert meta["checkpoint_sha256"] == hashes[0] and meta["wait_promotion"] is False
        with gzip.open(path, "rt", encoding="utf8") as stream:
            header = json.loads(stream.read(4096).split('"anchors":')[0].rstrip(", ") + "}")
        assert header["scale"] == SCALE and header["window_h"] == WINDOW_H == .5
        first = len(targets)
        for index, item in enumerate(anchors_from(path)):
            targets.append(-item["cost"] / SCALE)
            predictions.append(item["sample"]["old_value"])
            selection = eligible(item["sample"])
            if selection is not None:
                row = inspect(item, selection, models)
                rows.append(dict(tag=tag, index=index, corpus_index=len(targets)-1, **row))
        assert len(targets) - first == meta["anchors"]
        original = [r for r in rows if r["tag"] == tag and r["index"] < N_PER_ROLLOUT]
        counts = previous["per_rollout"][tag]["groups"]["outbound_strictly_shorter"]["flat"]
        assert len(original) == counts["n"] and sum(r["best_out_after"] for r in original) == counts["outbound"]
        print(f"{tag}: archived probabilities and original cohort verified", flush=True)
    assert len(targets) == fit["anchors"] == fit["fit"]["selected"]
    residual = np.array(targets) - predictions
    rms = float(np.sqrt(np.mean((residual * SCALE) ** 2)))
    assert math.isclose(rms, fit["noise_weighted_minutes"], rel_tol=1e-10)
    adv = torch.tensor(targets, dtype=torch.float32) - torch.tensor(predictions, dtype=torch.float32)
    center, sd = float(adv.mean()), float(adv.std(unbiased=False))
    normal = ((adv - center) / sd).numpy()
    for row in rows:
        row["standardized_advantage"] = float(normal[row.pop("corpus_index")])
    return rows, dict(n=len(targets), mean_advantage=center*SCALE, sd_advantage=sd*SCALE, rms=rms,
                      max_logp_error=max(r["logp_error"] for r in rows),
                      max_value_error=max(r["value_error"] for r in rows),
                      decision_sha256=previous["inputs"], checkpoint_sha256=hashes,
                      training_fit_sha256=file_sha256(FLAT / "training/fit-3.json"))


def day_range(values, days, n_days):
    # Resample contiguous three-day runs, keeping all four trajectories for a day together.
    counts = np.bincount(days, minlength=n_days)
    sums = np.bincount(days, weights=values, minlength=n_days)
    rng = np.random.default_rng(SEED)
    starts = rng.integers(n_days, size=(4000, math.ceil(n_days / 3)))
    draw = ((starts[:, :, None] + np.arange(3)) % n_days).reshape(4000, -1)[:, :n_days]
    totals = counts[draw].sum(1)
    return np.quantile(sums[draw].sum(1)[totals > 0] / totals[totals > 0], [.025, .975]).tolist()


def contrast(out_weight, in_weight, advantage, days, tags, n_days):
    difference = advantage * (out_weight - in_weight)
    def arm(w):
        return dict(selected=int((w > 0).sum()), effective_n=float(w.sum()**2 / (w @ w)),
                    max_weight=float(w.max()))
    return dict(out_minus_in=float(difference.mean()), range_95=day_range(difference, days, n_days),
                per_rollout={tag: float(difference[tags == tag].mean()) for tag in sorted(set(tags))},
                outbound=arm(out_weight), inbound=arm(in_weight))


def summarize(rows, n_days):
    def column(name):
        return np.asarray([r[name] for r in rows])
    out = column("chosen_out")
    pre, post, p_in = column("p_out"), column("p_out_after"), column("p_in")
    assert np.allclose(pre + p_in, 1)
    cost, predicted, z = column("observed_cost"), column("predicted_cost"), column("standardized_advantage")
    residual = predicted - cost
    days = (column("time_s") // DAY_S).astype(int)
    args = residual, days, column("tag"), n_days
    choices = {}
    for name, mask in (("inbound", ~out), ("outbound", out)):
        choices[name] = dict(n=int(mask.sum()), positive_standardized=int((z[mask] > 0).sum()),
                             mean_cost=float(cost[mask].mean()), mean_predicted_cost=float(predicted[mask].mean()),
                             mean_advantage=float(residual[mask].mean()), mean_standardized=float(z[mask].mean()))
    pair_out = (column("chosen") == column("shortest_out")) / column("p_shortest_out")
    pair_in = (column("chosen") == column("reference_in")) / column("p_reference_in")
    slope = (out - pre) * z
    return dict(n=len(rows), observed=choices, first_day=int(days.min()), last_day=int(days.max()),
                flow_contrast=contrast(out / pre, (~out) / p_in, *args),
                candidate_contrast=contrast(pair_out, pair_in, *args),
                initial_actor_outward_slope=float(slope.mean()), slope_range_95=day_range(slope, days, n_days),
                mean_p_out_before=float(pre.mean()), mean_p_out_after=float(post.mean()),
                p_out_increased=int((post > pre).sum()), p_out_decreased=int((post < pre).sum()),
                best_out_before=int(column("best_out_before").sum()), best_out_after=int(column("best_out_after").sum()))


def main():
    torch.set_num_threads(1)
    rows, inputs = collect()
    primary = [r for r in rows if r["index"] < N_PER_ROLLOUT]
    remaining = [r for r in rows if r["index"] >= N_PER_ROLLOUT]
    assert len(primary) == 824
    # Include draining days if there were still eligible decisions after day 30.
    n_days = max(30, 1 + int(max(r["time_s"] for r in rows) // DAY_S))
    report = dict(inputs=inputs, days_with_drain=n_days, bootstrap_seed=SEED, bootstrap_draws=4000,
                  primary=summarize(primary, n_days), remaining=summarize(remaining, n_days))
    path = FLAT / "learning-signal-824.jsonl.gz"
    content = "".join(json.dumps(row, allow_nan=False) + "\n" for row in primary)
    path.write_bytes(gzip.compress(content.encode("utf8"), mtime=0))
    report["primary_rows_sha256"] = file_sha256(path)
    (FLAT / "learning-signal.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
