"""YR-332-bz step 1: score a changed first choice by the next 1, 5 and 10 dispatches of its block (actual costs only).

The paired development runs of YR-332-cb are reused: three-day inputs, one decision changed, the classic shortest-job
rule (no 24-minute promotion) everywhere else, final ledgers in build/yr332_joint_turnaround/rule-headroom. Those
ledgers have no dispatch times, so every run is replayed on the same frozen copy (fa00b1f9) and only the dispatch
times of the decision's block are recorded. A dispatch is a decision of that block that assigns at least one real-work
(SERVE) option; two cranes in one decision count once; the changed decision itself is dispatch 0.
Controls replay to the end and must reproduce YR-332-cb's ledgers and decision points. A branch must reach its
decision point unchanged (YR-332-cb's prefix check), and stops after the tenth dispatch.

  record <load> control          replay the rule to the end; dispatch times after every decision point
  record <load> <slot> <alt>     replay one branch until the tenth dispatch after its changed decision
  all [--workers N]              every pending run, then the summary
  summarize                      horizon scores against the final winner
"""
import argparse
import gzip
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rule_headroom as rh  # noqa: E402  (puts the frozen copy first on sys.path)
import month_crane_replay as mcr  # noqa: E402
from yard_rl.v7.world.contract.schema import CandidateKind  # noqa: E402
from yard_rl.v7.world.integrated.resolver import CentralResolver  # noqa: E402

import numpy as np  # noqa: E402

REPO = rh.REPO
CB_OUT, CB_RUNS = rh.OUT, rh.ROOT
ROOT = rh.CACHE / "dispatch-count"
OUT = REPO / "outputs/reports/yr332_dispatch_count_horizon"
COUNTS = (1, 5, 10)
WINDOW_S = 1800.
EPS = 1e-6
BOOT, BOOT_SEED = 2000, 33226

LOG = dict(terminal=None, points={}, dispatches=[], stop_slot=None, after=0)


class StopReplay(BaseException):   # the rule policy turns Exception into WAIT
    pass


_initial_world = mcr.initial_world


def _capturing_initial_world(*args, **kwargs):
    LOG["terminal"] = _initial_world(*args, **kwargs)
    return LOG["terminal"]


mcr.initial_world = _capturing_initial_world


def _logging_resolve(self, sim, decision, generated):
    """YR-332-cb's recorder (decision points, forced option), plus the dispatch log of every block."""
    index, known = rh.STATE["counter"], set(rh.STATE["events"])
    resolution = rh._recording_resolve(self, sim, decision, generated)
    for slot in set(rh.STATE["events"]) - known:
        LOG["points"][slot] = dict(key=id(sim), decision=index, t=sim.clock)
    serve = [r for r in resolution.resolutions if r.action == CandidateKind.SERVE]
    if serve:
        items = [generated[r.crane_id].items[r.chosen_candidate_id] for r in serve]
        if any(g.candidate_id != r.chosen_candidate_id for g, r in zip(items, serve)):
            raise RuntimeError("Candidate list is not indexed by candidate id")
        LOG["dispatches"].append((id(sim), index, sim.clock, len(serve), sum(bool(g.job_ref.is_vessel) for g in items)))
        target = LOG["points"].get(LOG["stop_slot"])
        if target is not None and id(sim) == target["key"] and index > target["decision"]:
            LOG["after"] += 1
            if LOG["after"] >= max(COUNTS):
                raise StopReplay
    return resolution


def replay(load, name, stop_slot=None):
    LOG.update(points={}, dispatches=[], stop_slot=stop_slot, after=0)
    CentralResolver.resolve = _logging_resolve
    started, stopped = time.monotonic(), False
    try:
        result = rh.run("SPT_UNGUARDED", False, info_path=rh.INPUTS[load] / "input.json", manifest_dir=rh.INPUTS[load],
                        folder=ROOT / str(load) / name)
        if not result["complete"]:
            raise RuntimeError(f"{load}/{name} left work unfinished")
    except StopReplay:
        stopped = True
    return time.monotonic() - started, stopped


def after(slot):
    p = LOG["points"][slot]
    names = {id(sim): bid for bid, sim in LOG["terminal"].blocks.items()}
    rows = [dict(decision=d[1], t=d[2], serve=d[3], vessel=d[4]) for d in LOG["dispatches"]
            if d[0] == p["key"] and d[1] > p["decision"]][:max(COUNTS)]
    return dict(decision=p["decision"], t=p["t"], block=names[p["key"]], dispatches=rows)


def same_ledgers(a, b):
    return (gzip.open(a / "trucks.jsonl.gz", "rb").read() == gzip.open(b / "trucks.jsonl.gz", "rb").read()
            and (a / "ships.json").read_bytes() == (b / "ships.json").read_bytes())


def record_control(load):
    seconds, stopped = replay(load, "control")
    reference = rh.read(CB_OUT / str(load) / "control-events.json")
    events = json.loads(json.dumps({str(k): v for k, v in sorted(rh.STATE["events"].items())}))
    if stopped or events != reference["events"] or rh.STATE["counter"] != reference["decisions"]:
        raise RuntimeError("The control did not reproduce YR-332-cb's decision points")
    if not same_ledgers(ROOT / str(load) / "control", CB_RUNS / str(load) / "control"):
        raise RuntimeError("The control did not reproduce YR-332-cb's ledgers")
    rh.save(OUT / str(load) / "dispatches" / "control.json",
            dict(name="control", seconds=seconds, identical_to_cb=True, points={str(s): after(s) for s in sorted(LOG["points"])}))


def record_branch(load, slot, alt):
    reference = rh.read(CB_OUT / str(load) / "control-events.json")["events"][str(slot)]
    rh.STATE.update(target=slot, alt=alt, control=reference)
    name = f"s{slot:02d}-a{alt}"
    seconds, stopped = replay(load, name, stop_slot=slot)
    forced = rh.read(CB_OUT / str(load) / "runs" / f"{name}.json")["forced"]
    if rh.STATE["forced"] != forced:
        raise RuntimeError("The branch did not force YR-332-cb's option")
    rh.save(OUT / str(load) / "dispatches" / f"{name}.json",
            dict(name=name, slot=slot, alt=alt, seconds=seconds, stopped_after_last_count=stopped, forced=forced, **after(slot)))


def pool(commands, workers):
    running, failed = {}, []
    commands = list(commands)
    while commands or running:
        while commands and len(running) < workers:
            name, arguments, log_path = commands.pop(0)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log = log_path.open("w", encoding="utf8")
            running[name] = (subprocess.Popen([sys.executable, "-X", "utf8", __file__, *arguments],
                                              stdout=log, stderr=subprocess.STDOUT), log)
        time.sleep(5)
        for name, (proc, log) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                del running[name]
                if proc.returncode:
                    failed.append(name)
                print(time.strftime("%H:%M:%S"), f"{name} exit {proc.returncode}", flush=True)
    return failed


def run_all(workers):
    controls = [(f"{load}/control", ["record", str(load), "control"], ROOT / str(load) / "logs" / "control.log")
                for load in rh.INPUTS if not (OUT / str(load) / "dispatches" / "control.json").exists()]
    failed = pool(controls, workers)
    if failed:
        raise RuntimeError(f"Controls failed: {failed}")
    commands = []
    for load in sorted(rh.INPUTS, reverse=True):          # longest first
        events = rh.read(CB_OUT / str(load) / "control-events.json")["events"]
        for s, e in events.items():
            for a in range(len(e["alternatives"])):
                name = f"s{int(s):02d}-a{a}"
                if not (OUT / str(load) / "dispatches" / f"{name}.json").exists():
                    commands.append((f"{load}/{name}", ["record", str(load), s, str(a)], ROOT / str(load) / "logs" / f"{name}.log"))
    print(time.strftime("%H:%M:%S"), f"{len(commands)} branches pending", flush=True)
    failed = pool(commands, workers)
    print(time.strftime("%H:%M:%S"), f"branches done, failed {failed}", flush=True)
    summarize()


def ledger(folder):
    trucks = [json.loads(x) for x in gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8")]
    ships = json.loads((folder / "ships.json").read_text(encoding="utf8"))
    return (np.array([r["gate"] for r in trucks]), np.array([r["finish"] for r in trucks]),
            np.array([s["start"] for s in ships]), np.array([s["finish"] for s in ships]))


def interval(book, t0, t1):
    """Terminal cost between t0 and t1 (truck minutes in the terminal + 67 x ship working minutes); exact sums."""
    gate, finish, start, end = book
    truck = math.fsum(np.clip(np.minimum(finish, t1) - np.maximum(gate, t0), 0., None).tolist()) / 60
    ship = math.fsum(np.clip(np.minimum(end, t1) - np.maximum(start, t0), 0., None).tolist()) / 60
    return truck + rh.VESSEL_WEIGHT * ship


def horizon_scores(load):
    """Per decision point: options (rule first), final costs, and every horizon's score."""
    events = rh.read(CB_OUT / str(load) / "control-events.json")["events"]
    control = rh.read(OUT / str(load) / "dispatches" / "control.json")["points"]
    base = rh.read(CB_OUT / str(load) / "runs" / "control.json")
    points = []
    for s, e in events.items():
        names = ["control"] + [f"s{int(s):02d}-a{a}" for a in range(len(e["alternatives"]))]
        records = [control[s]] + [rh.read(OUT / str(load) / "dispatches" / f"{n}.json") for n in names[1:]]
        if len({r["block"] for r in records}) != 1:
            raise RuntimeError(f"{load} point {s}: blocks differ between options")
        finals = [base] + [rh.read(CB_OUT / str(load) / "runs" / f"{n}.json") for n in names[1:]]
        books = [ledger(CB_RUNS / str(load) / n) for n in names]
        t0 = e["t"]
        ends = {n: [r["dispatches"][n - 1]["t"] if len(r["dispatches"]) >= n else math.inf for r in records] for n in COUNTS}
        scores = {"30min": [interval(b, t0, t0 + WINDOW_S) for b in books]}
        for n in COUNTS:
            common = max(ends[n])
            scores[f"{n}_common"] = [interval(b, t0, common) for b in books]
            scores[f"{n}_own"] = [interval(b, t0, t) for b, t in zip(books, ends[n])]
        points.append(dict(load=load, slot=int(s), t=t0, block=records[0]["block"],
                           vessel=[bool(e.get("chosen_vessel"))] + [bool(a["vessel"]) for a in e["alternatives"]],
                           final=[f["weighted"] for f in finals], final_truck=[f["truck_minutes"] for f in finals],
                           final_ship=[f["ship_minutes"] for f in finals],
                           elapsed_min={str(n): [(t - t0) / 60 if t < math.inf else None for t in ends[n]] for n in COUNTS},
                           scores=scores))
    return points


def pair_credit(points, key, subset=None):
    """Rule-versus-alternative pairs: 1 when the score orders the pair like the final cost, 0.5 on a score tie."""
    credit, ties, excluded = [], 0, 0
    for p in points:
        for a in range(1, len(p["final"])):
            if subset == "truck_vessel" and p["vessel"][a] == p["vessel"][0]:
                continue
            final = p["final"][a] - p["final"][0]
            if abs(final) <= EPS:
                excluded += 1
                continue
            score = p["scores"][key][a] - p["scores"][key][0]
            ties += abs(score) <= EPS
            credit.append(.5 if abs(score) <= EPS else float((score > 0) == (final > 0)))
    return credit, ties, excluded


def point_credit(p, key):
    """Share of the score's best options that are the final best; extra final truck and ship minutes of that pick."""
    s, f = p["scores"][key], p["final"]
    picks = [i for i, x in enumerate(s) if x <= min(s) + EPS]
    best = [i for i, x in enumerate(f) if x <= min(f) + EPS]
    b = best[0]
    return (sum(i in best for i in picks) / len(picks),
            sum(p["final_truck"][i] - p["final_truck"][b] for i in picks) / len(picks),
            sum(p["final_ship"][i] - p["final_ship"][b] for i in picks) / len(picks))


def mean_pairs(points, key, subset=None):
    credit = pair_credit(points, key, subset)[0]
    return sum(credit) / len(credit) if credit else None


def bootstrap(points, keys, subset=None):
    """Point-level resampling within each load: pair agreement per key and its difference from the 30-minute score."""
    rng = random.Random(BOOT_SEED)
    by_load = {}
    for p in points:
        by_load.setdefault(p["load"], []).append(p)
    draws = {k: [] for k in keys}
    for _ in range(BOOT):
        sample = [g[rng.randrange(len(g))] for g in by_load.values() for _ in g]
        values = {k: mean_pairs(sample, k, subset) for k in keys}
        if any(v is None for v in values.values()):
            continue
        for k in keys:
            draws[k].append((values[k], values[k] - values["30min"]))
    out = {}
    for k in keys:
        v = sorted(d[0] for d in draws[k])
        d = sorted(d[1] for d in draws[k])
        m = len(v)
        out[k] = dict(agreement_95=[v[int(.025 * m)], v[int(.975 * m) - 1]],
                      minus_30min_95=[d[int(.025 * m)], d[int(.975 * m) - 1]], draws=m)
    return out


def judge(stats):
    """Pre-registered rule on the common-end scores, all pairs, all loads pooled."""
    better = [n for n in COUNTS if stats[f"{n}_common"]["minus_30min_95"][0] > 0]
    if not better:
        primary = ["30min"] + [f"{n}_common" for n in COUNTS]
        no_signal = all(stats[k]["agreement_95"][0] <= .5 <= stats[k]["agreement_95"][1] for k in primary)
        return dict(better_than_30min=[], chosen=None,
                    verdict="no signal from actual costs alone; choice deferred" if no_signal else "no advantage over 30 minutes")
    return dict(better_than_30min=better, chosen=None, verdict="see pairwise check between the better counts")


def summarize():
    keys = ["30min"] + [f"{n}_{v}" for n in COUNTS for v in ("common", "own")]
    points = [p for load in rh.INPUTS for p in horizon_scores(load)]
    report = dict(definition=dict(
        score="terminal cost from the changed decision to the horizon end: truck minutes in the terminal + 67 x ship working minutes",
        horizons={"30min": "30 minutes after the decision (the same window for every option)",
                  "N_common": "until every option of the point has decided its N-th later dispatch in the block",
                  "N_own": "until each option's own N-th later dispatch (no estimate of the remaining cost)"},
        truth="lowest final cost (YR-332-cb ledgers); pairs with equal final costs are left out",
        pair_credit="1 when the score orders rule and alternative like the final cost, 0.5 on a score tie"), loads={})
    for load in [*rh.INPUTS, "all"]:
        group = [p for p in points if load == "all" or p["load"] == load]
        entry = dict(points=len(group), pairs=sum(len(p["final"]) - 1 for p in group),
                     chance_point=sum(1 / len(p["final"]) for p in group) / len(group), horizons={})
        for k in keys:
            credit, ties, excluded = pair_credit(group, k)
            tv = pair_credit(group, k, "truck_vessel")[0]
            picks = [point_credit(p, k) for p in group]
            entry["horizons"][k] = dict(
                pair_agreement=sum(credit) / len(credit), pairs_compared=len(credit), score_ties=ties, final_ties=excluded,
                truck_vessel_pair_agreement=sum(tv) / len(tv) if tv else None, truck_vessel_pairs=len(tv),
                point_best_agreement=sum(c for c, _, _ in picks) / len(picks),
                extra_final_truck_minutes=sum(t for _, t, _ in picks) / len(picks),
                extra_final_ship_minutes=sum(s for _, _, s in picks) / len(picks))
        for n in COUNTS:
            values = sorted(x for p in group for x in p["elapsed_min"][str(n)] if x is not None)
            entry[f"elapsed_minutes_{n}"] = dict(median=values[len(values) // 2] if values else None,
                                                 unreached=sum(x is None for p in group for x in p["elapsed_min"][str(n)]))
        report["loads"][str(load)] = entry
    stats = bootstrap(points, keys)
    report["bootstrap_all_pairs"] = stats
    report["bootstrap_truck_vessel_pairs"] = bootstrap(points, keys, "truck_vessel")
    verdict = judge(stats)
    if verdict["better_than_30min"]:
        top = max(verdict["better_than_30min"], key=lambda n: report["loads"]["all"]["horizons"][f"{n}_common"]["pair_agreement"])
        rng = random.Random(BOOT_SEED + 1)
        by_load = {}
        for p in points:
            by_load.setdefault(p["load"], []).append(p)
        for n in sorted(verdict["better_than_30min"]):
            diffs = []
            for _ in range(BOOT):
                sample = [g[rng.randrange(len(g))] for g in by_load.values() for _ in g]
                diffs.append(mean_pairs(sample, f"{n}_common") - mean_pairs(sample, f"{top}_common"))
            diffs.sort()
            if n == top or diffs[int(.025 * BOOT)] <= 0 <= diffs[int(.975 * BOOT) - 1]:
                verdict.update(chosen=n, verdict=f"{n} dispatches: better than 30 minutes and not distinguishable from the best count")
                break
    report["judgement"] = verdict
    report["points"] = points
    rh.save(OUT / "summary.json", report)
    a = report["loads"]["all"]
    print(f"all: points {a['points']}, pairs {a['pairs']}, point chance {100*a['chance_point']:.1f}%")
    for k in keys:
        h, b = a["horizons"][k], stats[k]
        print(f"  {k:10s} pairs {100*h['pair_agreement']:.1f}% {[round(100*x, 1) for x in b['agreement_95']]} "
              f"vs 30min {[round(100*x, 1) for x in b['minus_30min_95']]}, point best {100*h['point_best_agreement']:.1f}%, "
              f"truck-vessel {100*(h['truck_vessel_pair_agreement'] or 0):.1f}% (n {h['truck_vessel_pairs']}), ties {h['score_ties']}")
    print("judgement:", verdict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["record", "all", "summarize"])
    parser.add_argument("load", type=int, nargs="?", choices=sorted(rh.INPUTS))
    parser.add_argument("which", nargs="?", help="'control' or a decision-point slot")
    parser.add_argument("alt", type=int, nargs="?")
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    rh.verify()
    rh.torch.set_num_threads(1)
    if args.command == "summarize":
        summarize()
    elif args.command == "all":
        run_all(args.workers)
    elif args.which == "control":
        record_control(args.load)
    else:
        record_branch(args.load, int(args.which), args.alt)
