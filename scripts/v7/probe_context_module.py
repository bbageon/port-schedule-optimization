"""Prototype of a block-history context module on the paper's ES policy (YR-332-eb).

Checks, on stored real decision states: (1) zero-initialised output reproduces every ES choice exactly,
(2) parameter count, (3) latency per decision, (4) how many choices change when only the new output
layer is perturbed, for three injection points (evolution strategy needs roughly 20 %, YR-332-ch).
History tokens here are standardised random numbers with a block-specific mean; no performance claim.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys
import time

sys.path[:0] = ['src', 'scripts/v7']
import torch  # noqa: E402
from torch import nn  # noqa: E402
from joint_turnaround_train import decode  # noqa: E402
from value_stability import restore  # noqa: E402
from yard_rl.v7.crane.actor_critic import gather, node_mean, pack_states  # noqa: E402

MODEL = 'build/yr332_joint_turnaround/es-training/models/theta-16.pt'
STATES = 'build/yr332_joint_turnaround/gate-age/flat/wave-3-0/decisions.json.gz'
OUT = Path('outputs/reports/yr332_in_context_design/context-module.json')
TOKENS, TOKEN_DIM, CLOCK_DIM, INPUTS, N = 72, 12, 4, 10, 1500
SIGMAS = dict(crane=(.5, 2., 10.), pair_scale=(.5, 1., 2.), input_weight=(2., 10., 30.))


class HistoryContext(nn.Module):
    """Crane nodes attend to the hourly history of their own block; the last layer starts at zero.

    target: crane = added to the crane node, pair_scale = scales the pair embedding,
    input_weight = history-dependent weights on the pair inputs, added to the score.
    """

    def __init__(self, width=32, heads=4, target='crane'):
        super().__init__()
        self.target, self.heads = target, heads
        self.token = nn.Linear(TOKEN_DIM, width)
        self.clock = nn.Linear(CLOCK_DIM, width)
        self.q, self.k, self.v = (nn.Linear(width, width, bias=False) for _ in range(3))
        self.out = nn.Linear(width, INPUTS if target == 'input_weight' else width)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, cranes, tokens, clock):
        b, c, d = cranes.shape
        split = lambda x: x.reshape(b, -1, self.heads, d // self.heads).transpose(1, 2)
        h = self.token(tokens)
        q = self.q(cranes + self.clock(clock).unsqueeze(1))
        mixed = nn.functional.scaled_dot_product_attention(split(q), split(self.k(h)), split(self.v(h)))
        return self.out(mixed.transpose(1, 2).reshape(b, c, d))


def logits(net, batch, context=None, tokens=None, clock=None):
    x, oi, ci, valid = batch[:4]
    edge = net.embedding(x)
    ops, ov = node_mean(edge, oi, valid)
    mac, cv = node_mean(edge, ci, valid)
    extra = 0.
    if context is not None:
        c = context(mac, tokens, clock)
        if context.target == 'crane':
            mac = mac + c
        elif context.target == 'input_weight':
            extra = (gather(c, ci) * x).sum(-1)
        else:
            edge = edge * (1 + gather(c, ci))
    for block in net.blocks:
        ops, mac = block(ops, mac, edge, oi, ci, valid, ov, cv)
    return net.actor(torch.cat((gather(ops, oi), gather(mac, ci), edge), -1)).squeeze(-1).add(extra).masked_fill(~valid, -torch.inf)


def first_choice(ll, samples):
    return [max(s.masks[k], key=lambda i: float(row[i])) for row, s in zip(ll, samples)
            for k in [next(k for k, m in enumerate(s.masks) if len(m) > 1)]]


def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    net = restore(MODEL)[0]
    rows = json.load(gzip.open(STATES, 'rt', encoding='utf-8'))
    rows = rows['anchors']
    rows = [r for r in rows[::max(1, len(rows) // (2 * N))] if any(len(m) > 1 for m in r['sample']['masks'])][:N]
    samples = [decode(r) for r in rows]
    blocks = sorted({r['block'] for r in rows})
    means = torch.randn(len(blocks), 1, TOKEN_DIM)
    index = [blocks.index(r['block']) for r in rows]
    tokens = means[index] + .5 * torch.randn(len(rows), TOKENS, TOKEN_DIM)
    angle = torch.tensor([r['global_observation']['decision_time'] % 86400 / 86400 for r in rows]) * 6.283185
    clock = torch.stack((angle.sin(), angle.cos(), (2 * angle).sin(), (2 * angle).cos()), 1)
    chunks = [slice(i, i + 250) for i in range(0, len(rows), 250)]
    batches = [pack_states([s.state for s in samples[c]]) for c in chunks]

    def choices(context=None):
        with torch.no_grad():
            return [x for b, c in zip(batches, chunks) for x in first_choice(logits(net, b, context, tokens[c], clock[c]), samples[c])]

    with torch.no_grad():
        reference = torch.cat([net(b)[0].masked_fill(~b[3], 0).flatten() for b in batches])
        rebuilt = torch.cat([logits(net, b).masked_fill(~b[3], 0).flatten() for b in batches])
    base = choices()
    out = dict(schema='context-module-probe-v1', decisions=len(rows), blocks=len(blocks), tokens=TOKENS,
               policy_parameters=sum(p.numel() for n, p in net.named_parameters() if n.split('.')[0] != 'critic'),
               rebuilt_forward_max_difference=float((reference - rebuilt).abs().max()), variants={})
    for target in ('crane', 'pair_scale', 'input_weight'):
        torch.manual_seed(1)
        ctx = HistoryContext(target=target)
        same = sum(a == b for a, b in zip(base, choices(ctx))) / len(base)
        flips = {}
        for sigma in SIGMAS[target]:
            r = []
            for seed in range(3):
                g = torch.Generator().manual_seed(seed)
                with torch.no_grad():
                    for p in ctx.out.parameters():
                        p.copy_(sigma * torch.randn(p.shape, generator=g))
                r.append(sum(a != b for a, b in zip(base, choices(ctx))) / len(base))
            flips[str(sigma)] = [round(x, 4) for x in r]
        out['variants'][target] = dict(new_parameters=sum(p.numel() for p in ctx.parameters()), output_layer_parameters=sum(p.numel() for p in ctx.out.parameters()), same_choice_at_zero_init=same, changed_choices_by_sigma=flips)
    # Reference: the paper's own noise (0.032 on every existing policy weight), and the score gap it has to overcome.
    with torch.no_grad():
        top = torch.cat([logits(net, b)[(b[3].sum(1) > 1)].topk(2, 1).values for b in batches])
    gap = (top[:, 0] - top[:, 1])[torch.isfinite(top[:, 1])]
    out['top_two_score_gap_quantiles'] = [round(float(q), 2) for q in gap.quantile(torch.tensor([.1, .25, .5, .75, .9]))]
    policy = [p for n, p in net.named_parameters() if n.split('.')[0] in ('embedding', 'blocks', 'actor')]
    keep, r = [p.detach().clone() for p in policy], []
    for seed in range(3):
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p, p0 in zip(policy, keep):
                p.copy_(p0 + .032 * torch.randn(p.shape, generator=g))
        r.append(round(sum(a != b for a, b in zip(base, choices())) / len(base), 4))
    with torch.no_grad():
        for p, p0 in zip(policy, keep):
            p.copy_(p0)
    out['changed_choices_existing_weights_sigma_0.032'] = r
    torch.set_num_threads(1)
    singles = [pack_states([s.state]) for s in samples[:300]]
    for name, c in (('current', None), ('with_context', ctx)):
        with torch.no_grad():
            for b in singles[:50]:
                logits(net, b, c, tokens[:1], clock[:1])
            t = time.perf_counter()
            for b in singles:
                logits(net, b, c, tokens[:1], clock[:1])
        out[f'milliseconds_per_decision_{name}'] = round((time.perf_counter() - t) / len(singles) * 1000, 2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
