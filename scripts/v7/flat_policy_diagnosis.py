"""YR-332-cc diagnostics A-D: why the learned crane policy stays close to uniform (read-only, no new simulation).

Run from the frozen no-promotion copy (../yr332-flat-fa00b1f9) so `short_window_train` reads bx condition 2's records.
The rule's choice is the legal option with the shortest planned duration (input column 5) in the first choice step.

  trajectory   A: spread, top-option probability and rule agreement per model on 20,000 fixed states
  signal       B: do the learning signals of updates 1-3 favour the rule's choice?
  imitate      C: can the same network learn the rule by imitation?
  stepsize     D: update 0 again with learning rate 0.0003 (must reproduce update-0), 0.001 and 0.003
"""
import argparse
import json
import math
from pathlib import Path
import random
import sys

FROZEN = Path.cwd()
sys.path[:0] = [str(FROZEN / "scripts/v7"), str(FROZEN / "src")]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import short_window_train as swt  # noqa: E402
from crane_devices import device_for  # noqa: E402
from joint_turnaround_train import MODEL_SEED, START  # noqa: E402
from value_stability import restore  # noqa: E402
from yard_rl.v7.crane.actor_critic import pack_states  # noqa: E402
from yard_rl.v7.crane.value_normalization import fit_value_head, normalized_ppo_update, restart_value_head  # noqa: E402
from yard_rl.v7.stage.seed_bundle import file_sha256  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/reports/yr332_flat_policy_diagnosis"
CACHE = Path("build/yr332_joint_turnaround")
FLAT_MODELS = CACHE / "gate-age/flat/models"
DUR = 5
swt.configure_gate_age("flat")


def save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


def states(tag, limit):
    """First `limit` stored decisions of one bx-2 training month, with the rule's pick of the first choice step."""
    out = []
    for s in swt.load(tag):
        legal = s.masks[0]
        if len(s.masks) == 1 and len(legal) >= 2:
            feats = s.state.features
            rule = min(legal, key=lambda i: float(feats[i][DUR]))
            out.append((s, legal, rule))
        if len(out) >= limit:
            break
    return out


def policy_stats(net, rows):
    spread = top = agree = on_rule = 0.
    with torch.no_grad():
        for b in range(0, len(rows), 256):
            batch = rows[b:b + 256]
            logits = net(pack_states([s.state for s, _, _ in batch]))[0].float().cpu()
            for k, (s, legal, rule) in enumerate(batch):
                p = torch.softmax(logits[k][legal], -1)
                spread += float(-(p * p.clamp_min(1e-12).log()).sum()) / math.log(len(legal))
                top += float(p.max())
                agree += legal[int(p.argmax())] == rule
                on_rule += float(p[legal.index(rule)])
    n = len(rows)
    return dict(states=n, spread=spread / n, top_probability=top / n, rule_agreement=agree / n, probability_on_rule=on_rule / n,
                chance=sum(1 / len(legal) for _, legal, _ in rows) / n)


def fixed_states():
    return states("wave-3-0", 20000)


def trajectory():
    rows = fixed_states()
    models = {"start": START}
    models.update({f"flat update-{u}": FLAT_MODELS / f"update-{u}.pt" for u in range(4)})
    models.update({f"one-hour update-{u}": CACHE / f"one-hour-flat/models/update-{u}.pt" for u in range(4)})
    models["bp update-3 (24-min)"] = CACHE / "short-window/models/update-3.pt"
    result = {}
    for name, path in models.items():
        net = restore(path)[0].eval()
        result[name] = policy_stats(net, rows)
        print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in result[name].items()}, flush=True)
    save("trajectory.json", dict(states="bx-2 wave-3-0, first 20,000 single-step decisions with 2+ options", models=result))


def signal():
    horizon = swt.setting(False)["horizon"]
    result = {}
    for u in (1, 2, 3):
        diffs_by_day = {}
        same, other = [], []
        for k in range(4):
            for s in swt.load(f"wave-{u}-{k}"):
                legal = s.masks[0]
                if len(s.masks) != 1 or len(legal) < 2:
                    continue
                feats = s.state.features
                rule = min(legal, key=lambda i: float(feats[i][DUR]))
                advantage = (s.target - s.old_value) * swt.SCALE
                day = (k, int(s.state.time_fraction * horizon // 86400))
                bucket = diffs_by_day.setdefault(day, ([], []))
                (bucket[0] if s.choices[0] == rule else bucket[1]).append(advantage)
                (same if s.choices[0] == rule else other).append(advantage)
        days = [d for d, (a, b) in diffs_by_day.items() if a and b]
        rng = random.Random(332 + u)
        boots = []
        for _ in range(2000):
            pick = [days[rng.randrange(len(days))] for _ in days]
            a = [x for d in pick for x in diffs_by_day[d][0]]
            b = [x for d in pick for x in diffs_by_day[d][1]]
            boots.append(np.mean(a) - np.mean(b))
        boots.sort()
        allv = np.array(same + other)
        result[f"update-{u}"] = dict(
            samples=len(allv), rule_chosen=len(same), other_chosen=len(other),
            mean_advantage_rule_chosen=float(np.mean(same)), mean_advantage_other=float(np.mean(other)),
            difference=float(np.mean(same) - np.mean(other)), difference_95=[float(boots[50]), float(boots[1949])],
            advantage_sd=float(np.std(allv)), difference_in_sd=float((np.mean(same) - np.mean(other)) / np.std(allv)),
            sign_supports_rule=float((sum(x > np.mean(allv) for x in same) + sum(x < np.mean(allv) for x in other)) / len(allv)))
        print(f"update-{u}", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in result[f'update-{u}'].items()}, flush=True)
    save("signal.json", dict(definition="advantage = (target - stored value) x 1,000 weighted minutes; first choice step; "
                                        "difference = mean advantage when the sampled choice was the rule's minus otherwise",
                             updates=result))


def imitate(epochs=20):
    device = device_for("train")
    torch.manual_seed(MODEL_SEED + 4000)
    train, valid = states("wave-0-0", 60000), states("wave-3-0", 20000)
    net, _, _ = restore(START, device=device)
    net.train()
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    history = [dict(epoch=0, **{k: v for k, v in policy_stats(net.eval(), valid).items() if k in ("rule_agreement", "spread")})]
    rng = random.Random(MODEL_SEED + 4001)
    for epoch in range(1, epochs + 1):
        net.train()
        order = list(range(len(train)))
        rng.shuffle(order)
        total = 0.
        for b in range(0, len(order), 256):
            batch = [train[i] for i in order[b:b + 256]]
            logits = net(pack_states([s.state for s, _, _ in batch]))[0]
            mask = torch.full_like(logits, -torch.inf)
            target = torch.zeros(len(batch), dtype=torch.long, device=logits.device)
            for k, (_, legal, rule) in enumerate(batch):
                mask[k, legal] = 0.
                target[k] = rule
            loss = torch.nn.functional.cross_entropy(logits + mask, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss) * len(batch)
        stats = policy_stats(net.eval(), valid)
        history.append(dict(epoch=epoch, train_loss=total / len(train), rule_agreement=stats["rule_agreement"], spread=stats["spread"]))
        print(history[-1], flush=True)
        if stats["rule_agreement"] >= .99:
            break
    save("imitation.json", dict(train="bx-2 wave-0-0 first 60,000", validation="bx-2 wave-3-0 first 20,000",
                                optimizer="Adam lr 0.001, batch 256, start model weights", history=history,
                                capable=history[-1]["rule_agreement"] >= .95))


def stepsize(rates=(3e-4, 1e-3, 3e-3)):
    device = device_for("train")
    tags = [f"wave-0-{k}" for k in range(4)]
    needed = swt.decisions_per_update()
    rows = fixed_states()
    reference = torch.load(FLAT_MODELS / "update-0.pt", map_location="cpu", weights_only=False)["state_dict"]
    result = {}
    for lr in rates:
        anchors = [s for tag in tags for s in swt.load(tag)]
        net, optimizer, _ = restore(START, device=device)
        probe = anchors[:256]
        with torch.no_grad():
            before = net(pack_states([s.state for s in probe]))[0]
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)
        restart_value_head(net, seed=MODEL_SEED + 3000)
        fit_value_head(net, anchors, seed=MODEL_SEED + 3001)
        with torch.no_grad():
            if not torch.equal(before, net(pack_states([s.state for s in probe]))[0]):
                raise ValueError("Fitting the value head moved an action score")
        for s, v in zip(anchors, swt.values(net, anchors)):
            s.old_value = v
        fit = normalized_ppo_update(net, optimizer, anchors, seed=MODEL_SEED + 1100, max_samples=needed, epochs=4, batch_size=64)
        state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        max_diff = max(float((state[k].float() - reference[k].float()).abs().max()) for k in reference)
        stats = policy_stats(net.eval(), rows)
        result[f"{lr:g}"] = dict(fit_means=fit.get("means"), max_weight_difference_vs_registered_update_0=max_diff, **stats)
        print(lr, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in result[f'{lr:g}'].items() if k != 'fit_means'},
              fit.get("means"), flush=True)
        del anchors, net
    save("stepsize.json", dict(update="bx-2 update 0 repeated; only the PPO learning rate differs", device=device, rates=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["trajectory", "signal", "imitate", "stepsize"])
    parser.add_argument("--train-device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    import os
    os.environ["YARD_TRAIN_DEVICE"] = args.train_device
    os.environ.setdefault("YARD_INFERENCE_DEVICE", "cpu")
    # The registered update ran with one CPU thread; the reproduction check needs the same.
    torch.set_num_threads(1 if args.command == "stepsize" else 4)
    {"trajectory": trajectory, "signal": signal, "imitate": imitate, "stepsize": stepsize}[args.command]()
