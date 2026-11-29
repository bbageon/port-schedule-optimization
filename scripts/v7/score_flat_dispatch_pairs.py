"""Audit and score the registered first-dispatch experiments from complete simulator ledgers."""
from collections import Counter, defaultdict
import gzip
import json
import math
import statistics

from flat_dispatch_pairs import FLAT, LOADS, MODEL, ROOT, SIM_COMMIT, read, save
from local_return_scope import port_calls_in_window
from yard_rl.v7.reward.joint_turnaround import VESSEL_TIME_WEIGHT
from yard_rl.v7.stage.seed_bundle import file_sha256


EPS = 1e-6
REPORT = FLAT / "dispatch-pairs"


def load_ledger(folder, stamp, jobs, call_blocks):
    result = read(folder / "result.json")
    assert result["manifest_sha256"] == stamp["sha256"] and result["checkpoint_sha256"] == file_sha256(MODEL)
    with gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8") as f:
        truck_list = list(map(json.loads, f))
    trucks = {r["job"]: r for r in truck_list}
    ships = {r["ship"]: r for r in read(folder / "ships.json")}
    counts = result["windows"]["all"]
    assert not (counts["unfinished_trucks"] or counts["unfinished_ships"])
    assert len(trucks) == len(truck_list) == counts["trucks"] and set(trucks) == jobs.keys()
    assert ships.keys() == call_blocks.keys() and len(ships) == counts["ships"]
    for job, r in trucks.items():
        assert jobs[job][1:] == (r["gate"], r["flow"]) and r["gate"] <= r["block"] <= r["start"] <= r["finish"]
    for ship, r in ships.items():
        assert len(r["stream_finishes"]) == len(call_blocks[ship]) and r["finish"] == max(r["stream_finishes"])
    assert math.isclose(math.fsum(r["finish"]-r["gate"] for r in trucks.values()) / 60 / len(trucks),
                        counts["truck_minutes"])
    assert math.isclose(math.fsum(r["finish"]-r["start"] for r in ships.values()) / 3600 / len(ships),
                        counts["ship_hours"])
    return trucks, ships, read(folder / "events.json")


def occupied(start, finish, t, end):
    return max(0., min(finish, end) - max(start, t)) / 60


def costs(ledger, t, block, jobs, call_blocks):
    trucks, ships, _ = ledger
    end = t + 1800
    local_trucks = math.fsum(occupied(r["gate"], r["finish"], t, end) for j, r in trucks.items()
                             if jobs[j][0] == block)
    participating = []
    for ship, r in ships.items():
        finishes = [f for b, f in zip(call_blocks[ship], r["stream_finishes"]) if b == block]
        if finishes:
            own = max(finishes)
            participating.append((r["start"], r["finish"], own, own == r["finish"]))
    results = {}
    for name, until in (("terminal_30m", end), ("terminal_final", math.inf)):
        truck = math.fsum(occupied(r["gate"], r["finish"], t, until) for r in trucks.values())
        ship = math.fsum(occupied(r["start"], r["finish"], t, until) for r in ships.values())
        results[name] = dict(truck_min=truck, vessel_min=ship, points=truck + VESSEL_TIME_WEIGHT*ship)
    # Same open-call condition and time clipping as the original flat target.
    ship_points = port_calls_in_window(participating, t, .5)
    results["block_30m"] = dict(truck_min=local_trucks, vessel_min=ship_points/VESSEL_TIME_WEIGHT,
                                points=local_trucks + ship_points)
    return results


def direction(points):
    if abs(points) <= EPS:
        return "tie"
    return "outbound" if points > 0 else "inbound"


def paired(load, slot, control, other, event, jobs, call_blocks):
    t = event["t"]
    bt, bs, _ = control
    ot, os, _ = other
    assert event["outbound_s"] < event["inbound_s"]
    assert jobs[event["inbound"]][2] == "GATE_IN" and jobs[event["outbound"]][2] == "GATE_OUT"
    assert bt[event["inbound"]]["start"] == t == ot[event["outbound"]]["start"]
    assert ot[event["inbound"]]["start"] > t and bt[event["outbound"]]["start"] > t
    for job, r in bt.items():
        for k in ("gate", "block", "start", "finish"):
            other_t = ot[job][k]
            assert r[k] == other_t or min(r[k], other_t) >= t-EPS
    for ship, r in bs.items():
        assert r["start"] == os[ship]["start"]
        assert all(a == b or min(a, b) >= t-EPS for a,b in zip(r["stream_finishes"], os[ship]["stream_finishes"]))
    base = costs(control, t, event["block"], jobs, call_blocks)
    alt = costs(other, t, event["block"], jobs, call_blocks)
    saved = {window: {k: v - alt[window][k] for k, v in metrics.items()} for window, metrics in base.items()}
    # Independent final comparison: all starts match, so just subtract each completion.
    truck = math.fsum(r["finish"] - ot[j]["finish"] for j, r in bt.items()) / 60
    vessel = math.fsum(r["finish"] - os[j]["finish"] for j, r in bs.items()) / 60
    assert abs(saved["terminal_final"]["points"] - truck - VESSEL_TIME_WEIGHT*vessel) < EPS
    focal = {flow: (bt[event[flow]]["finish"] - ot[event[flow]]["finish"]) / 60
             for flow in ("inbound", "outbound")}
    case = dict(load=load, slot=slot, event=event, cost_in_first=base, cost_out_first=alt, saved=saved,
                first_two_truck_minutes=focal, other_truck_minutes=truck - sum(focal.values()),
                trucks_changed=sum(r["finish"] != ot[j]["finish"] for j,r in bt.items()),
                ships_changed=sum(r["finish"] != os[j]["finish"] for j,r in bs.items()))
    changed = dict(load=load, slot=slot, t=t, block=event["block"],
                   trucks=[dict(job=j, block=jobs[j][0], gate=r["gate"], in_first_finish=r["finish"],
                                out_first_finish=ot[j]["finish"]) for j,r in bt.items() if r["finish"] != ot[j]["finish"]],
                   ships=[dict(ship=j, start=r["start"], blocks=call_blocks[j], in_first_streams=r["stream_finishes"],
                               out_first_streams=os[j]["stream_finishes"]) for j,r in bs.items()
                          if r["stream_finishes"] != os[j]["stream_finishes"]])
    return case, changed


def main():
    runs, cases, ledgers, empty = {}, [], [], []
    for load, seed in LOADS.items():
        base = ROOT / str(load)
        info = read(base / "input.json")
        assert file_sha256(base / info["path"]) == info["sha256"]
        with gzip.open(base / info["path"], "rt", encoding="utf8") as f:
            document = json.load(f)
        jobs = {e["job_id"]: (e["block"], e["arrival_s"], e["flow"]) for e in document["schedule"]}
        call_blocks = defaultdict(list)
        for vessels in document["vessels_by_day"].values():
            for r in vessels:
                call_blocks[r["ship"]].append(r["block"])
        control = load_ledger(base / "control", info, jobs, call_blocks)
        assert len(jobs) == 3*load and document["seed"] == seed
        folders = ["control", *(f"slot-{i}" for i in range(6))]
        runs[load] = dict(seed=seed, manifest=info, trucks=len(jobs), ships=len(call_blocks),
                          source_revision=read(base / "control/result.json")["code"],
                          files={folder: {name: file_sha256(base / folder / name) for name in
                                 ("result.json", "trucks.jsonl.gz", "ships.json", "events.json")} for folder in folders})
        for slot in range(6):
            other = load_ledger(base / f"slot-{slot}", info, jobs, call_blocks)
            event = control[2].get(str(slot))
            if event is None:
                assert not other[2] and other[:2] == control[:2]
                empty.append([load, slot])
                continue
            assert other[2] == {str(slot): event}
            case, changed = paired(load, slot, control, other, event, jobs, call_blocks)
            cases.append(case)
            ledgers.append(changed)
    counts = {}
    for key in ("block_30m", "terminal_30m", "terminal_final"):
        points = [r["saved"][key]["points"] for r in cases]
        counts[key] = dict(directions=dict(Counter(map(direction, points))), median=statistics.median(points))
    transitions = Counter((direction(r["saved"]["block_30m"]["points"]),
                           direction(r["saved"]["terminal_final"]["points"])) for r in cases)
    REPORT.mkdir(parents=True, exist_ok=True)
    deltas = REPORT / "changed-ledgers.json.gz"
    deltas.write_bytes(gzip.compress(json.dumps(ledgers, separators=(",", ":")).encode(), mtime=0))
    save(REPORT / "results.json", dict(simulator=SIM_COMMIT, checkpoint=file_sha256(MODEL), vessel_weight=VESSEL_TIME_WEIGHT,
         tolerance=EPS, changed_ledgers_sha256=file_sha256(deltas), runs=runs, cases=cases, empty_slots=empty, counts=counts,
         transitions=[dict(short=s, final=f, n=n) for (s,f),n in sorted(transitions.items())]))


if __name__ == "__main__":
    main()
