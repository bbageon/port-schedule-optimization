"""YR-332-bs: what 24-hour-discount training would cost on this machine (measurement only, no training).

YR-332-bq: for bp's signal level a 24-hour discount needs about 3.0 million decisions per update (bp/br: 331,520).
This measures the one-hour no-promotion training code where it ran (frozen copy ../yr332-brflat-47742ff8, run with
that folder as the working directory; `build` and its one-hour outputs are junctions to this repository):

  probe <seed> <days> --tag T     one training-month rollout (start model, sampling) stopped after <days> days:
                                  wall time, decisions collected and process memory at every simulated day
  rollouts <n> [--days D]         n probes at once (concurrency curve)
  update <months> [--epochs E]    load stored one-hour training months, one PPO pass on the GPU: time and memory
  summarize                       the full-run estimate
"""
import argparse
import ctypes
from ctypes import wintypes
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

FROZEN = Path.cwd()
sys.path[:0] = [str(FROZEN / "scripts/v7"), str(FROZEN / "src")]
os.environ.setdefault("YARD_TRAIN_DEVICE", "cuda")
os.environ.setdefault("YARD_INFERENCE_DEVICE", "cpu")

import torch  # noqa: E402
import one_hour_train as oht  # noqa: E402
oht.configure_no_promotion()
import month_crane_replay  # noqa: E402
from crane_devices import device_for  # noqa: E402  (sets the deterministic GPU mode the training used)
from value_stability import restore  # noqa: E402
from yard_rl.v7.crane.no_wait_promotion import NoWaitPromotionResolver  # noqa: E402
from yard_rl.v7.crane.update_threads import update_threads  # noqa: E402
from yard_rl.v7.crane.value_normalization import normalized_ppo_update  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/reports/yr332_day_horizon_cost"
ROOT = Path("build/yr332_joint_turnaround/day-horizon-cost")
DAY = 86400.
NEEDED = 3000500           # YR-332-bq, 24-hour discount
UPDATES = 4                # as in bp/br


class Counters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


_kernel = ctypes.WinDLL("kernel32")
_psapi = ctypes.WinDLL("psapi")
_kernel.GetCurrentProcess.restype = wintypes.HANDLE
_psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]


def memory():
    """This process's memory in GB: working set, its peak, private bytes and their peak."""
    c = Counters()
    c.cb = ctypes.sizeof(c)
    if not _psapi.GetProcessMemoryInfo(_kernel.GetCurrentProcess(), ctypes.byref(c), c.cb):
        raise OSError("GetProcessMemoryInfo failed")
    g = 2 ** 30
    return dict(working_gb=c.WorkingSetSize / g, peak_working_gb=c.PeakWorkingSetSize / g,
                private_gb=c.PagefileUsage / g, peak_private_gb=c.PeakPagefileUsage / g)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


class StopProbe(BaseException):   # the rule/policy wrappers turn Exception into WAIT
    pass


def probe(seed, days, tag):
    cfg = oht.setting(False)
    log = dict(started=time.monotonic(), day=0, marks=[])

    class Probe(NoWaitPromotionResolver):
        def resolve(self, sim, decision, gen_by_crane):
            day = int(sim.clock // DAY)
            if day > log["day"]:
                log["day"] = day
                log["marks"].append(dict(day=day, wall_s=time.monotonic() - log["started"], samples=len(self.samples),
                                         decisions=self.decisions, **memory()))
                if day >= days:
                    raise StopProbe
            return super().resolve(sim, decision, gen_by_crane)

    start_memory = memory()
    try:
        month_crane_replay.run("trained", False, info_path=cfg["train"], manifest_dir=cfg["manifests"],
                               checkpoint=oht.START, folder=ROOT / "probes" / tag, stochastic=True, sample_seed=seed,
                               horizon=cfg["horizon"], target_scale=oht.SCALE, resolver_factory=Probe)
    except StopProbe:
        pass
    else:
        raise RuntimeError("The month ended before the probe's last day")
    save(OUT / "probes" / f"{tag}.json", dict(tag=tag, seed=seed, days=days, start_memory=start_memory, marks=log["marks"]))


def rollouts(n, days, label=""):
    procs = []
    for i in range(n):
        tag = f"{label}n{n:02d}-{i:02d}"
        log_path = REPO / "build/yr332_joint_turnaround/day-horizon-cost/logs" / f"{tag}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        procs.append((tag, subprocess.Popen([sys.executable, "-X", "utf8", __file__, "probe", str(33228000 + 100 * n + i),
                                             str(days), "--tag", tag], cwd=FROZEN,
                                            stdout=log_path.open("w", encoding="utf8"), stderr=subprocess.STDOUT)))
    started = time.monotonic()
    failed = [tag for tag, p in procs if p.wait() != 0]
    if failed:
        raise RuntimeError(f"Probes failed: {failed}")
    rows = [json.loads((OUT / "probes" / f"{tag}.json").read_text(encoding="utf8")) for tag, _ in procs]
    walls = sorted(r["marks"][-1]["wall_s"] for r in rows)
    save(OUT / f"rollouts-{label}{n:02d}.json", dict(
        concurrent=n, days=days, python=sys.executable, torch=torch.__version__, wall_s_median=walls[len(walls) // 2], wall_s_max=walls[-1], wall_s_min=walls[0],
        elapsed_s=time.monotonic() - started, probes=[r["tag"] for r in rows],
        samples_median=sorted(r["marks"][-1]["samples"] for r in rows)[n // 2],
        peak_private_gb_max=max(r["marks"][-1]["peak_private_gb"] for r in rows)))
    print(f"n {n}: day {days} wall median {walls[len(walls) // 2]:.0f}s max {walls[-1]:.0f}s", flush=True)


def update_probe(months, epochs):
    """Wave 1 was collected by update-0's model; PPO checks that the stored behaviour matches the network, so the
    larger pass loads the same four months again as separate copies (memory and time scale as with new months)."""
    tags = [f"wave-1-{k}" for k in range(4)]
    copies = months // 4
    before = memory()
    t0 = time.monotonic()
    loaded = [{tag: oht.load(tag) for tag in tags} for _ in range(copies)]
    anchors = [s for group in loaded for tag in tags for s in group[tag][0]]
    load_s, loaded_memory = time.monotonic() - t0, memory()
    t1 = time.monotonic()
    following = {tag: oht.successor_values(tag, loaded[0][tag][1], None) for tag in tags}
    for s in anchors:
        s.target = -s.cost / oht.SCALE + (s.decay * following[s.tag][s.successor] if s.successor is not None else 0.)
    target_s = time.monotonic() - t1
    net, optimizer, _ = restore(oht.ROOT / "models" / "update-0.pt", device=device_for("train"))
    torch.cuda.reset_peak_memory_stats()
    t2 = time.monotonic()
    with update_threads():
        fit = normalized_ppo_update(net, optimizer, anchors, seed=oht.MODEL_SEED + 9100, max_samples=len(anchors),
                                    epochs=epochs, batch_size=64)
    ppo_s = time.monotonic() - t2
    save(OUT / f"update-{months:02d}.json", dict(
        months=tags * copies, anchors=len(anchors), epochs=epochs, model="one-hour-flat update-0 (collected wave 1)", load_s=load_s, target_s=target_s, ppo_s=ppo_s,
        ppo_ms_per_decision_epoch=1000 * ppo_s / (len(anchors) * epochs), memory_before=before, memory_loaded=loaded_memory,
        memory_after=memory(), gpu_peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
        fit={k: v for k, v in fit.items() if not isinstance(v, (list, dict))}))
    print(f"update {months} months: {len(anchors):,} anchors, load {load_s:.0f}s, ppo {ppo_s:.0f}s "
          f"({1000 * ppo_s / (len(anchors) * epochs):.3f} ms per decision-epoch), private {loaded_memory['private_gb']:.1f} GB", flush=True)


def run_all(days):
    """The registered sequence: concurrency curve first, then the update passes (nothing else running)."""
    for n in (4, 8, 12, 16, 20):
        if not (OUT / f"rollouts-{n:02d}.json").exists():
            rollouts(n, days)
    for months in (4, 16):
        if not (OUT / f"update-{months:02d}.json").exists():
            subprocess.run([sys.executable, "-X", "utf8", __file__, "update", str(months), "--epochs", "1"], cwd=FROZEN, check=True)
    summarize()


def summarize():
    runs = [json.loads((REPO / "outputs/reports/yr332_one_hour_flat/runs" / f"wave-{u}-{k}.json").read_text(encoding="utf8"))
            for u in range(4) for k in range(4)]
    nontrivial = sorted(r["nontrivial"] for r in runs)
    month_s = sorted(r["seconds"] for r in runs)
    report = dict(needed_per_update=NEEDED, updates=UPDATES, stored_months=len(runs),
                  nontrivial_per_month=dict(min=nontrivial[0], median=nontrivial[len(runs) // 2], max=nontrivial[-1]),
                  month_seconds_at_4=dict(min=month_s[0], median=month_s[len(runs) // 2], max=month_s[-1]))
    months = math.ceil(NEEDED / nontrivial[0])
    keep = math.ceil(NEEDED / months)
    report.update(months_per_update=months, kept_per_month=keep)

    # Full month = 2-day probe x (month / first two days) of the stored training months (4 at once, same code).
    day2 = []
    for u in range(4):
        for k in range(4):
            daily = json.loads((REPO / f"build/yr332_joint_turnaround/one-hour-flat/wave-{u}-{k}/progress.json")
                               .read_text(encoding="utf8"))["daily"]
            day2.append(next(d["elapsed_s"] for d in daily if d["day"] == 2))
    ratios = sorted(r["seconds"] / d for r, d in zip(runs, day2))
    ratio = ratios[len(ratios) // 2]
    curve = {json.loads(p.read_text(encoding="utf8"))["concurrent"]: json.loads(p.read_text(encoding="utf8"))
             for p in sorted(OUT.glob("rollouts-[0-9]*.json"))}
    gpu_env = json.loads((OUT / "rollouts-cuda-04.json").read_text(encoding="utf8"))
    slow = sorted(day2)[len(day2) // 2] / curve[4]["wall_s_median"]     # speed of the stored training run versus now
    report["rollouts"] = dict(month_over_two_days=ratio, stored_training_two_days_s=sorted(day2)[len(day2) // 2],
                              slower_then_than_now=slow, gpu_environment_two_days_s_at_4=gpu_env["wall_s_median"],
                              curve={n: dict(two_days_s_max=r["wall_s_max"], two_days_s_median=r["wall_s_median"],
                                             month_h=r["wall_s_max"] * ratio / 3600) for n, r in curve.items()})

    # Memory of one rollout at the end of a month: day-1 level + growth per collected decision.
    marks = [json.loads((OUT / "probes" / f"{t}.json").read_text(encoding="utf8"))["marks"]
             for r in curve.values() for t in r["probes"]]
    slope = max((m[-1]["private_gb"] - m[0]["private_gb"]) / (m[-1]["samples"] - m[0]["samples"]) for m in marks)
    first = max(m[0]["private_gb"] for m in marks)
    rollout_gb = first + slope * (nontrivial[-1] - min(m[0]["samples"] for m in marks))

    # Update: loading and PPO scale with decisions (4 and 16 months measured); update 0 also refits the value head.
    a, b = (json.loads((OUT / f"update-{m:02d}.json").read_text(encoding="utf8")) for m in (4, 16))
    per_anchor_gb = (b["memory_loaded"]["private_gb"] - a["memory_loaded"]["private_gb"]) / (b["anchors"] - a["anchors"])
    loaded_gb = a["memory_loaded"]["private_gb"] + per_anchor_gb * (NEEDED - a["anchors"])
    ppo_extra_gb = b["memory_after"]["peak_private_gb"] - b["memory_loaded"]["private_gb"]
    log = (REPO / "build/yr332_joint_turnaround/one-hour-flat/campaign.log").read_text(encoding="utf-8-sig").splitlines()

    def clock(text):
        h, m, s = (int(x) for x in next(l for l in log if text in l).split()[0][-8:].split(":"))
        return 3600 * h + 60 * m + s
    first_update_extra_s = (clock("update 0: successor values ready") - clock("update 0: 331,520 decisions loaded")) \
        * NEEDED / 331520
    update_s = (b["load_s"] / b["anchors"] * NEEDED + b["target_s"] / b["anchors"] * NEEDED
                + b["ppo_ms_per_decision_epoch"] / 1000 * NEEDED * 4)
    report["update"] = dict(seconds=update_s, first_update_extra_s=first_update_extra_s, loaded_gb=loaded_gb,
                            peak_gb=loaded_gb + ppo_extra_gb, gpu_peak_gb=b["gpu_peak_gb"],
                            ppo_ms_per_decision_epoch=b["ppo_ms_per_decision_epoch"])
    bytes_per_anchor = sorted(((REPO / f"build/yr332_joint_turnaround/one-hour-flat/{r['tag']}/anchors.jsonl.gz").stat().st_size
                               + (REPO / f"build/yr332_joint_turnaround/one-hour-flat/{r['tag']}/successors.jsonl.gz").stat().st_size)
                              / r["anchors"] for r in runs)[len(runs) // 2]
    report["storage_gb"] = bytes_per_anchor * keep * months * UPDATES / 1e9
    report["rollout_gb_per_month"] = rollout_gb

    plans = {}
    for n in (4, 8, months):
        nearest = min((c for c in curve if c >= n), default=max(curve))
        month_s = curve[nearest]["wall_s_max"] * ratio
        waves = math.ceil(months / n)
        evaluation_s = curve[4]["wall_s_max"] * ratio
        total = UPDATES * (waves * month_s + update_s) + first_update_extra_s + evaluation_s
        plans[n] = dict(at_once=n, waves_per_update=waves, month_h=month_s / 3600, update_h=update_s / 3600,
                        total_h=total / 3600, total_h_at_stored_speed=(total + UPDATES * waves * month_s * (slow - 1)) / 3600,
                        rollout_memory_gb=n * rollout_gb, peak_memory_gb=max(n * rollout_gb, loaded_gb + ppo_extra_gb))
    report["plans"] = plans
    save(OUT / "summary.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("rollouts",)}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["probe", "rollouts", "update", "all", "summarize"])
    parser.add_argument("a", nargs="?", type=int)
    parser.add_argument("b", nargs="?", type=int)
    parser.add_argument("--tag")
    parser.add_argument("--label", default="")
    parser.add_argument("--days", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    if args.command == "probe":
        torch.set_num_threads(1)
        probe(args.a, args.b, args.tag)
    elif args.command == "rollouts":
        rollouts(args.a, args.days, args.label)
    elif args.command == "update":
        update_probe(args.a, args.epochs)
    elif args.command == "all":
        run_all(args.days)
    else:
        summarize()
