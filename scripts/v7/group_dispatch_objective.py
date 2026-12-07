"""Outcome-supervised GRPO and GSPO on complete yard-dispatch trajectories."""
import gzip
import math
import pickle
import statistics

import numpy as np
import torch
from yard_rl.v7.crane.actor_critic import pack_states


class TraceWriter:
    """Stream the executed joint actions and their legal conditional choices, in fixed-size chunks."""

    def __init__(self, stream, chunk=64):
        self.stream, self.chunk = stream, chunk
        self.rows = []
        self.count = 0

    def append(self, sample):
        self.rows.append(sample)
        self.count += 1
        if len(self.rows) == self.chunk:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        tensors = pack_states([s.state for s in self.rows])
        size, width = tensors[3].shape
        steps = max(len(s.choices) for s in self.rows)
        masks = np.zeros((size, steps, width), dtype=bool)
        picks = np.zeros((size, steps), dtype=np.int64)
        for i, row in enumerate(self.rows):
            for j, (allowed, chosen) in enumerate(zip(row.masks, row.choices, strict=True)):
                masks[i, j, allowed] = True
                picks[i, j] = chosen
            masks[i, len(row.choices):, 0] = True
        pickle.dump(([t.numpy() for t in tensors], masks, picks,
                     np.asarray([s.old_log_probability for s in self.rows], dtype=np.float32)),
                    self.stream, protocol=5)
        self.rows.clear()


def log_ratios(net, path):
    device = next(net.parameters()).device
    with gzip.open(path, "rb") as stream:
        while True:
            try:
                state, masks, picks, old = pickle.load(stream)
            except EOFError:
                return
            batch = tuple(torch.from_numpy(t) for t in state)
            logits, _ = net.actor_and_critic_input(batch)
            legal = torch.from_numpy(masks).to(device)
            chosen = torch.from_numpy(picks).to(device)
            scores = logits[:, None, :].masked_fill(~legal, -torch.inf)
            logp = scores.log_softmax(-1).gather(2, chosen.unsqueeze(-1)).squeeze(-1).sum(1)
            yield logp - torch.from_numpy(old).to(device)


def advantages(costs):
    spread = statistics.pstdev(costs)
    if not spread:
        return [0.] * len(costs)
    center = statistics.mean(costs)
    return [(center - cost) / spread for cost in costs]


def clipped_gain(log_ratio, advantage, epsilon):
    # Clip only the side on which PPO's minimum uses its constant branch.
    if advantage >= 0:
        z = log_ratio.clamp(max=math.log1p(epsilon))
    else:
        z = log_ratio.clamp(min=math.log1p(-epsilon))
    return advantage * z.exp()


def fit_epoch(net, opt, episodes, method, epsilon, *, check_behavior):
    """Equal weight per episode. The GSPO clipping decision uses every choice, even across chunks."""
    opt.zero_grad(set_to_none=True)
    replay_error = clipped_fraction = gain_total = 0.
    for path, count, advantage in episodes:
        if count <= 0:
            raise ValueError(f"Empty choice trajectory: {path}")
        scale = 1 / (len(episodes) * count)
        seen = 0
        if method == "gspo":
            with torch.no_grad():
                total = 0.
                for chunk in log_ratios(net, path):
                    total += chunk.double().sum().item()
                    seen += chunk.numel()
                    if check_behavior:
                        replay_error = max(replay_error, chunk.abs().max().item())
            if seen != count:
                raise ValueError("Truncated GSPO trajectory")
            # Chain rule through the length-normalized sequence ratio. No weights change between passes.
            mean = torch.tensor(total/count, dtype=torch.float64, requires_grad=True)
            gain = clipped_gain(mean, advantage, epsilon)
            slope, = torch.autograd.grad(gain, mean)
            if not torch.isfinite(slope) or not torch.isfinite(gain):
                raise ValueError("Nonfinite sequence ratio")
            gain_total += gain.item() / len(episodes)
            clipped_fraction += float((mean.item() > math.log1p(epsilon) if advantage > 0 else
                                       mean.item() < math.log1p(-epsilon)) and advantage != 0) / len(episodes)
            if not slope.item():
                continue
            seen = 0
        for chunk in log_ratios(net, path):
            seen += chunk.numel()
            if method == "gspo":
                loss = -slope.item() * scale * chunk.sum()
            else:
                if check_behavior:
                    replay_error = max(replay_error, chunk.detach().abs().max().item())
                gains = clipped_gain(chunk, advantage, epsilon)
                saturated = chunk > math.log1p(epsilon) if advantage > 0 else chunk < math.log1p(-epsilon)
                if advantage:
                    clipped_fraction += saturated.sum().item() * scale
                gain_total += gains.detach().sum().item() * scale
                loss = -gains.sum() * scale
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite policy loss")
            loss.backward()
        if seen != count:
            raise ValueError("Truncated dispatch trajectory")
    if check_behavior and replay_error > 0.001:
        raise ValueError(f"Behavior policy log-probabilities failed replay: {replay_error}")
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
    if any(advantage for _, _, advantage in episodes):
        opt.step()
    return dict(gain=gain_total, clipped_share=clipped_fraction, grad_norm=float(norm),
                replay_error=replay_error if check_behavior else None)
