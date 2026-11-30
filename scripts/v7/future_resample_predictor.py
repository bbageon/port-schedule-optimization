"""YR-332-cd: the 30-minute score plus an ideal estimate of the remaining cost (resampled futures).

In these inputs every truck has a public reservation R from the start, and its actual arrival is A = R + e with e a
normal error (sd 600 s) clipped at +-1,200 s; a truck becomes visible at its notice time A - lead. An estimate of the
remaining cost after T = (decision time + 30 minutes) may use the state at T and the reservations, not the errors of
trucks still unannounced at T. Here that estimate is computed exactly up to sampling: for K futures, every truck
announced after T gets a new error drawn by the same rule (keeping its notice after T and its day), and the same
branch is run to the end. Rule choice and alternatives of a point share each future. The score of an option is the
mean final cost over the K futures (costs up to T are the actual ones).

Development branches of YR-332-cb/bz, loads 3,500 and 7,500 a day. Each run must reach its decision point unchanged
and must match YR-332-cb's ledger for everything that happened before T.

  future <load> <slot> <k>             write the k-th resampled input of a decision point
  run <load> <slot> <k> <option>       option 'rule' or an alternative index; final costs of one future
  all [--workers N]                    every future and run, then the summary
  summarize                            pair agreement against the actual final winner
"""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rule_headroom as rh  # noqa: E402  (puts the frozen copy first on sys.path)
from dataclasses import asdict  # noqa: E402
from yard_rl.v7.stage.fixed_seed import as_audit_input, fixed_seed_audit  # noqa: E402
from yard_rl.v7.stage.orders import orders_from_schedule  # noqa: E402
from yard_rl.v7.stage.seed_inventory import enumerate_inventory  # noqa: E402
from yard_rl.v7.world.integrated.resolver import CentralResolver  # noqa: E402

REPO = rh.REPO
CB_OUT, CB_RUNS = rh.OUT, rh.ROOT
BZ = REPO / "outputs/reports/yr332_dispatch_count_horizon/summary.json"
ROOT = rh.CACHE / "future-resample"
OUT = REPO / "outputs/reports/yr332_future_resample"
LOADS = (3500, 7500)
FUTURES = 3
HORIZON_S = 1800.
ERROR_SD, ERROR_CLIP, TRIES = 600., 1200., 20
DAY = 86400.
EPS = 1e-6
BOOT, BOOT_SEED = 2000, 33227


def events(load):
    return rh.read(CB_OUT / str(load) / "control-events.json")["events"]


def options(event):
    return ["rule"] + [f"a{a}" for a in range(len(event["alternatives"]))]


def cb_name(slot, option):
    return "control" if option == "rule" else f"s{slot:02d}-{option}"


def future_dir(load, slot, k):
    return ROOT / str(load) / "futures" / f"s{slot:02d}-k{k}"


def make_future(load, slot, k):
    folder = future_dir(load, slot, k)
    if (folder / "input.json").exists():
        return
    base = rh.INPUTS[load]
    info = json.loads((base / "input.json").read_text(encoding="utf8"))
    document = json.load(gzip.open(base / info["path"], "rt", encoding="utf8"))
    horizon = events(load)[str(slot)]["t"] + HORIZON_S
    rng = random.Random(f"yr332-cd:{load}:{slot}:{k}")
    changed = kept = 0
    for e in document["schedule"]:
        arrival, lead = float(e["arrival_s"]), float(e["lead_s"])
        if arrival - lead < horizon:                      # visible by the end of the score window: unchanged
            continue
        for _ in range(TRIES):
            error = max(-ERROR_CLIP, min(ERROR_CLIP, rng.gauss(0., ERROR_SD)))
            new = round(float(e["reserved_s"]) + error, 3)
            if new - lead >= horizon and int(new // DAY) == e["day"]:
                e["arrival_s"] = e["gate_in_s"] = new
                changed += 1
                break
        else:
            kept += 1
    document["schedule"].sort(key=lambda e: e["arrival_s"])
    # The source registry and the public orders are derived from the schedule; rebuild them the input's own way.
    document["sources"] = enumerate_inventory(document["initial_inventory"], document["schedule"],
                                              document["vessels_by_day"], document["seed"])[0]
    document["orders"] = [asdict(o) for o in orders_from_schedule(as_audit_input(document))[0].values()]
    audit = fixed_seed_audit(document)
    if not audit["passed"]:
        raise RuntimeError(f"{load}/{slot}/{k}: the resampled input fails its contract")
    folder.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(document).encode("utf8")
    with gzip.open(folder / "input.json.gz", "wb") as stream:
        stream.write(raw)
    info.update(path="input.json.gz", sha256=rh.file_sha256(folder / "input.json.gz"),
                bytes=(folder / "input.json.gz").stat().st_size, content_sha256=hashlib.sha256(raw).hexdigest(),
                uncompressed_bytes=len(raw), resampled=dict(horizon_s=horizon, changed=changed, kept_after_tries=kept,
                                                            seed=f"yr332-cd:{load}:{slot}:{k}"))
    (folder / "input.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")


def truck_book(folder):
    return {r["job"]: (r["gate"], r["start"], r["finish"])
            for r in map(json.loads, gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8"))}


def same_before(new, old, horizon):
    """Every truck and ship event before the horizon is identical to YR-332-cb's run of the same option."""
    a, b = truck_book(new), truck_book(old)
    if a.keys() != b.keys():
        return False
    for job, (gate, start, finish) in b.items():
        g, s, f = a[job]
        for x, y in ((gate, g), (start, s), (finish, f)):
            if (x is not None and x < horizon or y is not None and y < horizon) and x != y:
                return False
    sa = {s["ship"]: s for s in json.loads((new / "ships.json").read_text(encoding="utf8"))}
    sb = {s["ship"]: s for s in json.loads((old / "ships.json").read_text(encoding="utf8"))}
    if sa.keys() != sb.keys():
        return False
    for ship, s in sb.items():
        for key in ("start", "finish"):
            x, y = s[key], sa[ship][key]
            if (x is not None and x < horizon or y is not None and y < horizon) and x != y:
                return False
    return True


def run_option(load, slot, k, option):
    event = events(load)[str(slot)]
    name = f"s{slot:02d}-k{k}-{option}"
    rh.STATE.update(target=None if option == "rule" else slot, alt=None if option == "rule" else int(option[1:]),
                    control=event)
    CentralResolver.resolve = rh._recording_resolve
    folder = ROOT / str(load) / "runs" / name
    started = time.monotonic()
    result = rh.run("SPT_UNGUARDED", False, info_path=future_dir(load, slot, k) / "input.json",
                    manifest_dir=future_dir(load, slot, k), folder=folder)
    if not result["complete"]:
        raise RuntimeError(f"{load}/{name} left work unfinished")
    seen = rh.STATE["events"].get(slot)
    keys = ("decision", "t", "prefix", "chosen", "alternatives")
    if seen is None or json.loads(json.dumps({x: seen[x] for x in keys})) != {x: event[x] for x in keys}:
        raise RuntimeError("The run did not reach the decision point unchanged")
    if option != "rule" and (rh.STATE["forced"] is None
                             or rh.STATE["forced"] != rh.read(CB_OUT / str(load) / "runs" / f"{cb_name(slot, option)}.json")["forced"]):
        raise RuntimeError("The run did not force YR-332-cb's option")
    horizon = event["t"] + HORIZON_S
    if not same_before(folder, CB_RUNS / str(load) / cb_name(slot, option), horizon):
        raise RuntimeError("The run differs from YR-332-cb before the horizon")
    rh.save(OUT / str(load) / "runs" / f"{name}.json",
            dict(name=name, load=load, slot=slot, k=k, option=option, seconds=time.monotonic() - started,
                 same_before_horizon=True, **rh.ledger_costs(folder)))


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
    for load in LOADS:
        for s in events(load):
            for k in range(1, FUTURES + 1):
                make_future(load, int(s), k)
    print(time.strftime("%H:%M:%S"), "futures written", flush=True)
    commands = []
    for load in sorted(LOADS, reverse=True):              # longest first
        for s, e in events(load).items():
            for k in range(1, FUTURES + 1):
                for option in options(e):
                    name = f"s{int(s):02d}-k{k}-{option}"
                    if not (OUT / str(load) / "runs" / f"{name}.json").exists():
                        commands.append((f"{load}/{name}", ["run", str(load), s, str(k), option],
                                         ROOT / str(load) / "logs" / f"{name}.log"))
    print(time.strftime("%H:%M:%S"), f"{len(commands)} runs pending", flush=True)
    failed = pool(commands, workers)
    print(time.strftime("%H:%M:%S"), f"runs done, failed {failed}", flush=True)
    summarize()


def credit(score, final):
    return .5 if abs(score) <= EPS else float((score > 0) == (final > 0))


def pairs(load):
    bz = {(p["load"], p["slot"]): p for p in rh.read(BZ)["points"]}
    rows = []
    for s, e in events(load).items():
        slot = int(s)
        actual = [rh.read(CB_OUT / str(load) / "runs" / f"{cb_name(slot, o)}.json")["weighted"] for o in options(e)]
        futures = [[rh.read(OUT / str(load) / "runs" / f"s{slot:02d}-k{k}-{o}.json")["weighted"] for o in options(e)]
                   for k in range(1, FUTURES + 1)]
        window = bz[(load, slot)]["scores"]["30min"]
        for a in range(1, len(actual)):
            d0 = actual[a] - actual[0]
            if abs(d0) <= EPS:
                continue
            dk = [f[a] - f[0] for f in futures]
            rows.append(dict(load=load, slot=slot, alt=a - 1, actual=d0, futures=dk,
                             vessel_pair=bool(e["alternatives"][a - 1]["vessel"]) != bool(e.get("chosen_vessel")),
                             predictor=credit(sum(dk) / len(dk), d0), single=[credit(d, d0) for d in dk],
                             window=credit(window[a] - window[0], d0)))
    return rows


def rank(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    r = [0.] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for m in range(i, j + 1):
            r[order[m]] = (i + j) / 2
        i = j + 1
    return r


def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def measures(rows):
    single = [c for r in rows for c in r["single"]]
    return dict(predictor=sum(r["predictor"] for r in rows) / len(rows), single_future=sum(single) / len(single),
                window_30min=sum(r["window"] for r in rows) / len(rows),
                predictor_minus_window=(sum(r["predictor"] for r in rows) - sum(r["window"] for r in rows)) / len(rows))


def bootstrap(rows):
    rng = random.Random(BOOT_SEED)
    by_point = {}
    for r in rows:
        by_point.setdefault((r["load"], r["slot"]), []).append(r)
    by_load = {}
    for key, group in by_point.items():
        by_load.setdefault(key[0], []).append(group)
    draws = []
    for _ in range(BOOT):
        sample = [r for points in by_load.values() for _ in points for r in points[rng.randrange(len(points))]]
        draws.append(measures(sample))
    out = {}
    for key in draws[0]:
        v = sorted(d[key] for d in draws)
        out[key] = [v[int(.025 * BOOT)], v[int(.975 * BOOT) - 1]]
    return out


def summarize():
    rows = [r for load in LOADS for r in pairs(load)]
    report = dict(definition=dict(
        predictor="mean final cost over 3 resampled futures (errors of trucks announced after decision + 30 min)",
        truth="actual final cost (YR-332-cb ledgers); pairs with equal actual final costs are left out",
        credit="1 when the score orders rule and alternative like the actual final cost, 0.5 on a score tie",
        window_30min="YR-332-bz actual 30-minute terminal cost (no estimate)"), loads={})
    for load in [*LOADS, "all"]:
        group = [r for r in rows if load == "all" or r["load"] == load]
        tv = [r for r in group if r["vessel_pair"]]
        x = [d for r in group for d in r["futures"]]
        y = [r["actual"] for r in group for _ in r["futures"]]
        report["loads"][str(load)] = dict(
            pairs=len(group), **measures(group), truck_vessel_pairs=len(tv),
            truck_vessel_predictor=sum(r["predictor"] for r in tv) / len(tv) if tv else None,
            pearson_future_vs_actual=pearson(x, y), spearman_future_vs_actual=pearson(rank(x), rank(y)),
            median_abs_actual=sorted(abs(r["actual"]) for r in group)[len(group) // 2],
            median_abs_future_minus_actual=sorted(abs(d - r["actual"]) for r in group for d in r["futures"])[len(x) // 2])
    ranges = bootstrap(rows)
    report["bootstrap_95"] = ranges
    low, high = ranges["predictor"]
    if low > .5 and ranges["predictor_minus_window"][0] > 0:
        verdict = "the ideal estimate separates the final winner: learning a remaining-cost estimate is the next step"
    elif low > .5:
        verdict = "above 50% but not better than the actual 30-minute cost"
    elif high >= .5:
        verdict = "not separated even when only arrival errors are unknown: close the horizon and estimate choice"
    else:
        verdict = "below 50%: the estimate orders pairs against the final winner"
    report["judgement"] = verdict
    report["pairs"] = rows
    rh.save(OUT / "summary.json", report)
    for load, r in report["loads"].items():
        print(f"{load}: pairs {r['pairs']}, predictor {100*r['predictor']:.1f}%, single future {100*r['single_future']:.1f}%, "
              f"30 min {100*r['window_30min']:.1f}%, pearson {r['pearson_future_vs_actual']:.3f}, "
              f"spearman {r['spearman_future_vs_actual']:.3f}, median |actual| {r['median_abs_actual']:.0f}, "
              f"median |future - actual| {r['median_abs_future_minus_actual']:.0f}")
    print("95%:", {k: [round(100 * v, 1) for v in r] for k, r in ranges.items()})
    print("judgement:", verdict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["future", "run", "all", "summarize"])
    parser.add_argument("load", type=int, nargs="?", choices=LOADS)
    parser.add_argument("slot", type=int, nargs="?")
    parser.add_argument("k", type=int, nargs="?")
    parser.add_argument("option", nargs="?")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    rh.verify()
    rh.torch.set_num_threads(1)
    if args.command == "summarize":
        summarize()
    elif args.command == "all":
        run_all(args.workers)
    elif args.command == "future":
        make_future(args.load, args.slot, args.k)
    else:
        run_option(args.load, args.slot, args.k, args.option)
