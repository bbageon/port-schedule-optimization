"""YR-332-de: why GSPO and GRPO did not learn. No training.

A (pre-registered decision): greedy validation of start + k x (generation 16 - start) on the policy vector,
   GSPO k = 1 (check), 5, 10, 20 and GRPO k = 1 (check), 15, 30, 60, plus the ES change shrunk to each method's
   moved distance. k = 1 must reproduce the campaign's own generation-16 validation receipts exactly.
B (report): gradient noise scale tr(Cov)/|mean|^2 of per-sample update directions (McCandlish et al. 2018).
   GSPO/GRPO: x = A / n_choices x grad sum_t log pi(a_t) over policy parameters (first-epoch gradient at ratio 1,
   the same for both methods), one sample per stochastic three-day run. ES: x = (u_plus - u_minus) x eps / sigma,
   one sample per antithetic pair (2 perturbations x 3 schedules = 6 runs).
Run from the frozen copy ../yr332-flat-fa00b1f9 (PYTHONPATH=src), like gspo16.py / grpo16.py. The registered
campaign files are only imported, never written.

  build <arm> | run <name> <seed> | part-a <arm> [--workers N] | noise <arm> <gen> | noise-es | summarize
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

SELF = Path(__file__).resolve()
sys.path.insert(0, str(SELF.parent))
REPO = SELF.parents[2]
OUT = REPO / "outputs/reports/yr332_direction_extension"
ROOT = REPO / "build/yr332_joint_turnaround/direction-extension"
MODELS = ROOT / "models"
CACHE = REPO / "build/yr332_joint_turnaround"
VALIDATION = (9924921, 9923372)
FACTORS = {"gspo": (1, 5, 10, 20), "grpo": (1, 15, 30, 60)}
MARGIN = 1.0                      # percentage points below the start network (two-run spread of the same method)
_engine = None


def engine(arm):
    """Import the campaign runner of this arm once per process (both patch the same campaign module)."""
    global _engine
    if _engine is None:
        _engine = importlib.import_module({"gspo": "gspo16", "grpo": "grpo16"}[arm])
    return _engine


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def vector(e, path):
    return e.ct.est.get_vector(e.ct.est.restore(path)[0])


def names(arm):
    return [f"{arm}-k{k:02d}" for k in FACTORS[arm]] + [f"es-at-{arm}"]


def build(arm):
    e = engine(arm)
    est, start = e.ct.est, e.ct.START
    # float64, then one rounding to float32: start + 1 x (theta16 - start) must equal theta16 bit for bit
    # (a float32 version differed in 180 of 39,521 weights by <= 4.7e-10 and failed the k = 1 check on 12/09).
    v0 = vector(e, start).double()
    learned = vector(e, CACHE / f"{arm}16/{arm}/theta-16.pt").double() - v0
    es = vector(e, e.ct.ROOT / "models/theta-16.pt").double() - v0
    shrink = float(learned.norm() / es.norm())
    rows = {f"{arm}-k{k:02d}": (k, (v0 + k * learned).float()) for k in FACTORS[arm]}
    rows[f"es-at-{arm}"] = (shrink, (v0 + shrink * es).float())
    v0 = v0.float()
    info = {}
    for name, (k, v) in rows.items():
        path = MODELS / f"{name}.pt"
        est.write_checkpoint(path, v, template=start)
        info[name] = dict(factor=k, distance=float((v - v0).double().norm()), sha256=e.sha(path))
    if not bool((vector(e, MODELS / f"{arm}-k01.pt") == vector(e, CACHE / f"{arm}16/{arm}/theta-16.pt")).all()):
        raise ValueError("k = 1 checkpoint is not generation 16")
    info["_reference"] = dict(start_sha256=e.sha(start), learned_distance=float(learned.norm()),
                              es_distance=float(es.norm()), cosine_learned_es=float(learned @ es / learned.norm() / es.norm()))
    save(OUT / f"checkpoints-{arm}.json", info)


def run(name, seed):
    arm = name.split("-")[-1] if name.startswith("es-at-") else name.split("-")[0]
    e = engine(arm)
    manifests = e.campaign.BASE / "inputs" / str(seed)
    info = manifests / "input.json"
    if read(info)["sha256"] != read(e.campaign.REG)["manifests"][str(seed)]:
        raise ValueError("Validation input changed")
    model = MODELS / f"{name}.pt"
    if e.sha(model) != read(OUT / f"checkpoints-{arm}.json")[name]["sha256"]:
        raise ValueError("Extension checkpoint changed")
    row = e.gt.replay(ROOT / "runs" / name / str(seed), model, info, manifests, None, e.ct.est.pls.HORIZON)
    save(OUT / "runs" / f"{name}-{seed}.json", dict(name=name, seed=seed, **row))


def part_a(arm, workers):
    if not (OUT / f"checkpoints-{arm}.json").exists():
        build(arm)
    jobs = [(n, s) for n in names(arm) for s in VALIDATION if not (OUT / "runs" / f"{n}-{s}.json").exists()]

    def one(job):
        path = ROOT / "logs" / f"{job[0]}-{job[1]}.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf8") as log:
            subprocess.run([sys.executable, "-X", "utf8", str(SELF), "run", job[0], str(job[1])],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, jobs))
    judge(arm)


def total(paths):
    rows = [read(p) for p in paths]
    return sum(r["weighted"] for r in rows), all(r.get("complete", True) for r in rows)


def judge(arm):
    rule = total([REPO / f"outputs/reports/yr332_es_training/runs/{s}-rule.json" for s in VALIDATION])[0]
    start = total([CACHE / f"gspo16/gspo/g00/{s}/-1/receipt.json" for s in VALIDATION])[0]
    final = total([CACHE / f"{arm}16/{arm}/g16/{s}/-1/receipt.json" for s in VALIDATION])[0]
    checkpoints = read(OUT / f"checkpoints-{arm}.json")
    rows = {}
    for n in names(arm):
        cost, complete = total([OUT / "runs" / f"{n}-{s}.json" for s in VALIDATION])
        rows[n] = dict(factor=checkpoints[n]["factor"], distance=checkpoints[n]["distance"], complete=complete,
                       vs_rule_pct=100 * (cost / rule - 1), vs_start_pct=100 * (cost / start - 1))
    start_pct = 100 * (start / rule - 1)
    check = abs(total([OUT / "runs" / f"{arm}-k01-{s}.json" for s in VALIDATION])[0] - final) <= 1e-6 * final
    extended = [r["vs_rule_pct"] for n, r in rows.items() if n.startswith(f"{arm}-k") and r["factor"] > 1 and r["complete"]]
    verdict = ("check failed" if not check else "step too short" if min(extended) <= start_pct - MARGIN
               else "no useful signal")
    save(OUT / f"part-a-{arm}.json", dict(rule=rule, start=start, start_vs_rule_pct=start_pct,
                                          generation16_vs_rule_pct=100 * (final / rule - 1), k1_reproduces_generation16=check,
                                          threshold_vs_rule_pct=start_pct - MARGIN, rows=rows, verdict=verdict,
                                          reference=checkpoints["_reference"]))
    print(arm, verdict, flush=True)


def stats(x, runs_per_sample):
    import torch
    x = x.double()
    n = x.shape[0]
    mean = x.mean(0)
    trace = float(((x - mean) ** 2).sum() / (n - 1))
    square = float((mean ** 2).sum())
    signal = square - trace / n
    generator = torch.Generator().manual_seed(0)
    cosines = []
    for _ in range(200):
        p = torch.randperm(n, generator=generator)
        a, b = x[p[:n // 2]].mean(0), x[p[n // 2:2 * (n // 2)]].mean(0)
        cosines.append(float(a @ b / a.norm() / b.norm()))
    return dict(samples=n, runs_per_sample=runs_per_sample, trace_cov=trace, mean_square=square,
                signal_square_unbiased=signal, mean_norm=square ** 0.5,
                noise_scale_samples=trace / signal if signal > 0 else None,
                noise_scale_runs=trace / signal * runs_per_sample if signal > 0 else None,
                split_half_cosine=statistics.mean(cosines))


def noise(arm, gen):
    import torch
    from group_dispatch_objective import advantages, log_ratios
    e = engine(arm)
    cfg = read(e.campaign.REG)
    directory = e.campaign.ROOT / arm
    model = e.gt.model_at(directory, gen)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = e.ct.est.restore(model, device=device)[0]
    params = e.ct.est.policy_params(net)
    scores, gains, groups = [], [], []
    for group, seed in enumerate(cfg["training"][gen]):
        folders = [directory / f"g{gen:02}" / str(seed) / str(i) for i in range(cfg["group_size"])]
        rows = [read(f / "receipt.json") for f in folders]
        for f, row, adv in zip(folders, rows, advantages([r["weighted"] for r in rows]), strict=True):
            if row["model"] != e.sha(model) or row["trace_sha256"] != e.sha(f / "actions.gz"):
                raise ValueError(f"Trace does not belong to the model: {f}")
            for p in params:
                p.grad = None
            for chunk in log_ratios(net, f / "actions.gz"):
                chunk.sum().backward()
            grads = [torch.zeros_like(p) if p.grad is None else p.grad for p in params]
            scores.append(torch.cat([g.reshape(-1) for g in grads]).cpu() / row["choices"])   # h = mean score
            gains.append(adv)
            groups.append(group)
    h = torch.stack(scores).double()
    a = torch.tensor(gains, dtype=torch.float64)[:, None]
    g = torch.tensor(groups)
    (ROOT / "noise").mkdir(parents=True, exist_ok=True)
    torch.save(dict(h=h.float(), advantage=a.squeeze(1), group=g), ROOT / "noise" / f"{arm}-g{gen:02}.pt")
    # Within a schedule the advantages sum to zero, so the shared part of h cancels in the batch gradient but
    # splits with opposite signs between halves. Subtracting the schedule mean of h keeps the batch gradient
    # exactly and removes that artefact (12/09 amendment; the plain samples are reported too).
    centred = h - torch.stack([h[g == k].mean(0) for k in range(int(g.max()) + 1)])[g]
    save(OUT / "noise" / f"{arm}-g{gen:02}.json", dict(arm=arm, generation=gen, model_sha256=e.sha(model),
                                                       plain=stats(a * h, 1), group_centred=stats(a * centred, 1)))


def noise_es():
    import torch
    e = engine("gspo")
    est, ct = e.ct.est, e.ct
    plan = read(ct.OUT / "inputs.json")
    size = est.get_vector(est.restore(ct.START)[0]).numel()
    out = {}
    for g in range(16):
        seeds = plan["training"][g]
        keys = [f"d{i:02d}-{x}" for i in range(est.PAIRS) for x in "pm"]
        cost = [sum(read(ct.OUT / "runs" / f"{s}-g{g:02d}-{k}.json")["weighted"] for s in seeds) for k in keys]
        utility = dict(zip(keys, est.centered_ranks(cost)))
        x = torch.stack([(utility[f"d{i:02d}-p"] - utility[f"d{i:02d}-m"]) * est.direction(g, i, size) / est.SIGMA
                         for i in range(est.PAIRS)])
        recorded = read(ct.OUT / "generations" / f"g{g:02d}.json")["gradient_norm"]
        row = stats(x, 2 * len(seeds))
        row["recorded_gradient_norm"] = recorded
        row["reconstruction_ok"] = abs(row["mean_norm"] - recorded) <= 1e-3 * recorded
        out[str(g)] = row
    early = [out[str(g)] for g in range(4)]
    trace, signal = statistics.mean(r["trace_cov"] for r in early), statistics.mean(r["signal_square_unbiased"] for r in early)
    save(OUT / "noise" / "es.json", dict(generations=out, pooled_0_3=dict(
        trace_cov=trace, signal_square_unbiased=signal,
        noise_scale_runs=trace / signal * 2 * 3 if signal > 0 else None)))


def summarize():
    out = {}
    for arm in ("gspo", "grpo"):
        if (OUT / f"part-a-{arm}.json").exists():
            out[f"part_a_{arm}"] = read(OUT / f"part-a-{arm}.json")
    for path in sorted((OUT / "noise").glob("*.json")):
        out[f"noise_{path.stem}"] = read(path)
    es, gspo0 = out.get("noise_es"), out.get("noise_gspo-g00")
    if es and gspo0:
        b = gspo0["group_centred"]["noise_scale_runs"]
        out["noise_ratio_R"] = None if b is None else b / es["pooled_0_3"]["noise_scale_runs"]
        out["noise_ratio_note"] = "None = no detectable signal in 96 runs (noise scale above any finite batch)"
    save(OUT / "summary.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "run", "part-a", "noise", "noise-es", "summarize"])
    parser.add_argument("args", nargs="*")
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    import torch
    torch.set_num_threads(1)                      # like the campaign runners; other trainings share the CPU
    if a.command == "build":
        build(a.args[0])
    elif a.command == "run":
        run(a.args[0], int(a.args[1]))
    elif a.command == "part-a":
        part_a(a.args[0], a.workers)
    elif a.command == "noise":
        noise(a.args[0], int(a.args[1]))
    elif a.command == "noise-es":
        noise_es()
    else:
        summarize()
