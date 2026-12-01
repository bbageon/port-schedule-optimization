"""Replay historical PPO models from the frozen worktree, or summarize paired validation ledgers."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path


MODELS = {
    "ppo30": ("gate-age/flat", "yr332_gate_age_curve/flat"),
    "ppo60": ("one-hour-flat", "yr332_one_hour_flat"),
}
REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "build/yr332_joint_turnaround/es-training"
REPORT = REPO / "outputs/reports/yr332_es_training"


def replay(name):
    import es_training as es

    es.torch.set_num_threads(1)
    es.torch.set_num_interop_threads(1)
    model_folder, historical_report = MODELS[name]
    checkpoint = es.ROOT.parent / model_folder / "models/update-3.pt"
    historical = es.read(es.REPO / "outputs/reports" / historical_report / "evaluation/retrained/configuration.json")
    if es.file_sha256(checkpoint) != historical["checkpoint_sha256"]:
        raise ValueError(f"{name}: checkpoint differs from the previously evaluated model")
    for seed in es.read(es.OUT / "inputs.json")["validation"]:
        reference = es.read(es.ROOT / "runs" / f"{seed}-final-04/configuration.json")
        base = es.ROOT / "inputs" / str(seed)
        folder = RAW / "reference-replay" / f"{seed}-{name}"
        result = es.month_crane_replay.run(
            "trained", False, info_path=base / "input.json", manifest_dir=base,
            checkpoint=checkpoint, folder=folder, stochastic=False, horizon=es.pls.HORIZON,
            resolver_factory=es.NoWaitPromotionResolver, inference_device="cpu",
        )
        config = es.read(folder / "configuration.json")
        for field in ("seed", "manifest_sha256", "days", "code", "inference_device"):
            if config[field] != reference[field]:
                raise ValueError(f"{name}, {seed}: {field} differs from generation 4")
        if config["checkpoint_sha256"] != historical["checkpoint_sha256"]:
            raise ValueError(f"{name}, {seed}: replay used a different checkpoint")
        es.save(REPORT / "reference-replay" / f"{seed}-{name}.json", dict(
            policy=name, complete=result["complete"], configuration=config, **es.pls.costs(folder),
        ))
        print(f"{name}, {seed}: comparison ledger saved", flush=True)


def read(path):
    return json.loads(path.read_bytes())


def vessel_streams(seed, manifest):
    path = RAW / "inputs" / str(seed) / "input.json.gz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest
    with gzip.open(path, "rt", encoding="utf8") as stream:
        days = json.load(stream)["vessels_by_day"]
    by_ship = defaultdict(list)
    # The replay writes stream_finishes in manifest encounter order, not by crane number.
    for rows in days.values():
        for row in rows:
            by_ship[row["ship"]].append(row)
    return by_ship


def read_run(seed, name, manifest, streams=None):
    subdir = "reference-replay" if name in MODELS else "runs"
    folder = RAW / subdir / f"{seed}-{name}"
    saved = read(REPORT / subdir / f"{seed}-{name}.json")
    config = read(folder / "configuration.json")
    assert config["manifest_sha256"] == manifest and config["seed"] == seed
    assert config["code"].startswith("fa00b1f9") and saved["complete"]
    if name in MODELS:
        assert config == saved["configuration"]
    else:
        assert config["checkpoint_sha256"] == saved["model_sha256"]
    with gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8") as stream:
        trucks = [json.loads(line) for line in stream]
    ships = read(folder / "ships.json")
    books = {}
    for key, rows, start in (("job", trucks, "gate"), ("ship", ships, "start")):
        index = {}
        for row in rows:
            assert row["finish"] is not None and row[key] not in index
            assert math.isclose(row["finish"] - row[start], row["seconds"], abs_tol=1e-6)
            index[row[key]] = (row[start], row.get("flow"), row["seconds"] / 60)
        books[key] = index
    truck = math.fsum(row[2] for row in books["job"].values())
    ship = math.fsum(row[2] for row in books["ship"].values())
    weighted = truck + 67 * ship
    assert (len(trucks), len(ships)) == (saved["trucks"], saved["ships"])
    for actual, field in ((truck, "truck_minutes"), (ship, "ship_minutes"), (weighted, "weighted")):
        assert math.isclose(actual, saved[field], rel_tol=1e-12, abs_tol=1e-6)
    totals = dict(trucks=len(trucks), ships=len(ships), truck_minutes=truck, ship_minutes=ship, weighted=weighted)
    for flow in ("GATE_IN", "GATE_OUT"):
        elapsed = [minutes for _, category, minutes in books["job"].values() if category == flow]
        totals[flow + "_count"] = len(elapsed)
        totals[flow + "_minutes"] = math.fsum(elapsed)
    assert totals["GATE_IN_count"] + totals["GATE_OUT_count"] == len(trucks)

    if streams is None:
        streams = vessel_streams(seed, manifest)
    assert books["ship"].keys() == streams.keys()
    books["LOAD"], books["DISCHARGE"] = {}, {}
    for call in ships:
        rows = streams[call["ship"]]
        assert len(rows) == rows[0]["sts"] == len(call["stream_finishes"])
        last = {}
        for row, finish in zip(rows, call["stream_finishes"]):
            work = row["work"]
            assert work in ("LOAD", "DISCHARGE") and row["start_s"] == call["start"] <= finish
            last[work] = max(last.get(work, finish), finish)
        assert max(last.values()) == call["finish"]
        for work, finish in last.items():
            books[work][call["ship"]] = (call["start"], None, (finish - call["start"]) / 60)
    for work in ("LOAD", "DISCHARGE"):
        totals[work + "_count"] = len(books[work])
        totals[work + "_minutes"] = math.fsum(row[2] for row in books[work].values())
    hashes = {file: hashlib.sha256((folder / file).read_bytes()).hexdigest()
              for file in ("trucks.jsonl.gz", "ships.json")}
    return totals, books, dict(config=config, ledger_sha256=hashes)


def compare_choices(new, previous):
    by_group = {}
    for kind in ("job", "ship", "DISCHARGE", "LOAD"):
        assert new[kind].keys() == previous[kind].keys()
        for entity, (start, flow, minutes) in new[kind].items():
            other_start, other_flow, other_minutes = previous[kind][entity]
            assert (start, flow) == (other_start, other_flow)
            delta = minutes - other_minutes
            for group in ((kind, flow) if flow is not None else (kind,)):
                counts = by_group.setdefault(group, dict(faster=0, tied=0, slower=0, delta_minutes=0.0))
                outcome = "faster" if delta < -1e-6 else "slower" if delta > 1e-6 else "tied"
                counts[outcome] += 1
                counts["delta_minutes"] += delta
    return by_group


def summarize():
    seeds = read(REPORT / "inputs.json")["validation"]
    names = ("rule", "ppo30", "ppo60", "final-00", "final-04")
    schedules, pooled, paired = {}, {}, {}
    for seed in seeds:
        manifest = read(RAW / "inputs" / str(seed) / "input.json")["sha256"]
        streams = vessel_streams(seed, manifest)
        runs = {name: read_run(seed, name, manifest, streams) for name in names}
        results = {name: dict(totals=t, provenance=p) for name, (t, _, p) in runs.items()}
        comparisons = {name: compare_choices(runs["final-04"][1], runs[name][1]) for name in names[:-1]}
        schedules[seed] = dict(runs=results, generation4_vs=comparisons)
        for name, (totals, _, _) in runs.items():
            target = pooled.setdefault(name, {})
            for key, value in totals.items():
                target[key] = target.get(key, 0) + value
        for name, changes in comparisons.items():
            for group, metrics in changes.items():
                target = paired.setdefault(name, {}).setdefault(group, {})
                for key, value in metrics.items():
                    target[key] = target.get(key, 0) + value
    summary = dict(seeds=seeds, schedules=schedules, pooled=pooled, pooled_generation4_vs=paired)
    path = REPORT / "reference-replay/paired-summary.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(*MODELS, "summary"))
    action = parser.parse_args().action
    if action == "summary":
        summarize()
    else:
        replay(action)
