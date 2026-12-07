"""Replay the registered week up to D01-M1's verified finish and trace its Y06 loading stream."""
import argparse
import gzip
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import group_dispatch_week as week
from yard_rl.v7.stage.cargo_runtime import CargoBlock


SHIP = "D01-M1"
STREAM = SHIP + "-s0"
HOME = "Y06"
OUT = week.OUT / "ship-d01-m1"


class ShipFinished(Exception):
    """Stop after the fourth recorded crane finishes."""


def trace(arm):
    week.gt.torch.set_num_threads(1)
    plan = week.read(week.REG)
    expected = next(r for r in week.read(week.ROOT / "evaluations" / arm / "ships.json") if r["ship"] == SHIP)
    info = week.read(week.INFO)
    manifest = week.INPUT / info["path"]
    if week.sha(manifest) != plan["test"]["sha256"]:
        raise ValueError("Wrong weekly input")
    with gzip.open(manifest, "rt", encoding="utf8") as source:
        calls = [r for day in json.load(source)["vessels_by_day"].values() for r in day if r["ship"] == SHIP]
    stream = next(r for r in calls if r["key"] == STREAM)
    targets = {f"{HOME}:J-{STREAM}-{i:04d}": c for i, c in enumerate(stream["targets"])}
    starts = stream["start_s"]
    assert stream["block"] == HOME and stream["work"] == "LOAD"
    model = week.model(arm, plan)
    gt = week.gt
    gt.ct.smf.install(gt.ct.mcr)
    gt.ct.smf.registry.clear()
    resolver = gt.ct.est.NoWaitPromotionResolver
    finish, move, arrive = CargoBlock._vessel_finish, CargoBlock._sts_move, CargoBlock._transfer_arrive
    complete, finalize, observe = CargoBlock._complete, resolver._finalize, resolver.observe_global_epoch
    ends = {}
    sources = {}
    owners = {HOME}
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / f"{arm}.jsonl.gz"
    temp = path.with_suffix(".partial")
    with gzip.open(temp, "wt", encoding="utf8", compresslevel=4) as out:
        def emit(kind, t, **fields):
            out.write(json.dumps(dict(kind=kind, t=t, **fields), separators=(",", ":")) + "\n")

        def vessel_finish(sim, vid):
            finish(sim, vid)
            if vid in keys:
                ends[vid] = sim.vessels[vid].truth.actual_completion_s

        def sts_move(sim, vid):
            if vid != STREAM:
                return move(sim, vid)
            v = sim.vessels[vid]
            before, buffer = v.remaining_moves, v.buffer_level
            move(sim, vid)
            emit("quay", sim.clock, processed=v.remaining_moves < before, left=v.remaining_moves, buffer=buffer)

        def transfer_arrive(sim, vid):
            arrive(sim, vid)
            if vid == STREAM:
                emit("arrive", sim.clock)

        def yard_complete(sim, crane):
            active = sim._active_plans.get(crane)
            job = sim.jobs.get(active.job_id) if active and active.kind.value == "SERVE" else None
            if job and job.job_id in targets:
                box = targets[job.job_id]
                emit("yard", sim.clock, job=job.job_id, box=box, bid=sim.cargo_bid, crane=crane,
                     released=job.release_time, ready=sim.cargo_terminal.ready_times[box],
                     source=sim.cargo_terminal.sources[box], start=job.service_start, rehandles=active.rehandles)
            return complete(sim, crane)

        def dispatch(self, sim, decision, gen_by_crane, chosen, *rest):
            result = finalize(self, sim, decision, gen_by_crane, chosen, *rest)
            if sim.cargo_bid in owners and starts <= sim.clock <= expected["finish"]:
                for crane, gc in chosen.items():
                    group = gen_by_crane[crane].items
                    offered = [g.job_ref.job_id for g in group if g.feasible and g.kind.value == "SERVE"
                               and g.job_ref and (g.job_ref.job_id in targets or g.job_ref.job_id in sources)]
                    jid = gc.job_ref.job_id if gc.job_ref else None
                    job = sim.jobs.get(jid)
                    emit("dispatch", sim.clock, bid=sim.cargo_bid, crane=crane, n_cranes=len(chosen), offered=offered,
                         action=gc.kind.value, job=jid, flow=job.flow.value if job else None,
                         ship=job.vessel_id if job else None)
            return result

        def snapshot(self, terminal, t):
            observe(self, terminal, t)
            if not sources and t == 0:
                for box in targets.values():
                    source = terminal.sources[box]
                    owners.add(source["block"])
                    if source["source_job"]:
                        sources[source["source_job"]] = box
            if len(ends) == len(keys):
                raise ShipFinished
            if t < starts or t % 600:
                return
            pending = {jid: box for jid, box in targets.items() if box not in terminal.exit_times}
            if not 0 < len(pending) <= 12:
                return
            for jid, box in pending.items():
                bid = terminal.locations[box]
                sim = terminal.blocks[bid]
                j = sim.jobs[jid]
                c = sim.stacks.containers.get(box)
                emit("pending", t, bid=bid, job=jid, status=j.status.value, ready=terminal.ready_times.get(box),
                     pos=[c.bay, c.row, c.tier] if c else None, blockers=sim.stacks.blockers_above(box) if c else None,
                     cranes={k:[sim.fleet.get(k).state.position_bay, sim.fleet.get(k).state.assigned_job,
                                sim.fleet.get(k).down] for k in sim.fleet.ids()})

        keys = {r["key"] for r in calls}
        CargoBlock._vessel_finish, CargoBlock._sts_move, CargoBlock._transfer_arrive = vessel_finish, sts_move, transfer_arrive
        CargoBlock._complete, resolver._finalize, resolver.observe_global_epoch = yard_complete, dispatch, snapshot
        try:
            with TemporaryDirectory() as work:
                gt.replay(Path(work), model, week.INFO, week.INPUT, None, gt.ct.est.pls.HORIZON)
        except ShipFinished:
            pass
        actual = [ends[r["key"]] for r in calls]
        if actual != expected["stream_finishes"] or max(actual) != expected["finish"]:
            raise ValueError(f"Replay did not reproduce the original four finishes: {actual}")
        emit("verified", max(actual), manifest=week.sha(manifest), checkpoint=week.sha(model), streams=ends)
    temp.replace(path)


def summarize():
    """Match the yard, transfer and quay ledgers; count alternatives during the longest quay stall."""
    data = {}
    stages = {}
    for arm in ("grpo", "gspo"):
        with gzip.open(OUT / f"{arm}.jsonl.gz", "rt", encoding="utf8") as trace_file:
            rows = [json.loads(line) for line in trace_file]
        data[arm] = rows
        quay = [r for r in rows if r["kind"] == "quay" and r["processed"]]
        yard = {r["job"]: r for r in rows if r["kind"] == "yard"}
        arrivals = [r for r in rows if r["kind"] == "arrive"]
        assert [r["left"] for r in quay] == list(range(430, -1, -1))
        assert len(arrivals) == len(yard) == len({r["box"] for r in yard.values()}) == 431
        assert rows[-1]["kind"] == "verified" and rows[-1]["streams"][STREAM] == quay[-1]["t"]
        stages[arm] = quay, yard
    moves, jobs = stages["gspo"]
    _, other_jobs = stages["grpo"]
    assert {j: r["box"] for j, r in jobs.items()} == {j: r["box"] for j, r in other_jobs.items()}
    before, after = max(zip(moves, moves[1:]), key=lambda pair: pair[1]["t"] - pair[0]["t"])
    blocked = [r for r in data["gspo"] if r["kind"] == "quay" and not r["processed"]
               and before["t"] < r["t"] < after["t"]]
    assert len(blocked) == 1 and blocked[0]["buffer"] == after["buffer"] - 1 == 0
    wait_start = blocked[0]["t"]
    pending = {j: r for j, r in jobs.items() if r["t"] > wait_start}
    assert len(pending) == before["left"] and all(max(r["ready"], r["released"]) <= wait_start for r in pending.values())
    first_start = min(r["start"] for r in pending.values())
    options = [r for r in data["gspo"] if r["kind"] == "dispatch" and r["bid"] == HOME
               and wait_start <= r["t"] < first_start and r["n_cranes"] == 1
               and pending.keys() & set(r["offered"])]
    assert len({r["t"] for r in options}) == len(options)
    assert all(r["action"] == "SERVE" and r["job"] not in pending for r in options)
    for arm in data:
        original = next(r for r in week.read(week.ROOT / "evaluations" / arm / "ships.json") if r["ship"] == SHIP)
        assert data[arm][-1]["t"] == original["finish"] == max(data[arm][-1]["streams"].values())
    index = len(moves) - before["left"] - 1
    summary = dict(ship=SHIP, stream=STREAM, moves=len(moves), reference="grpo", policy="gspo",
                   finishes={arm: rows[-1] for arm, rows in data.items()}, moves_done=index+1,
                   quay_move_interval_s={arm: [seq[index]["t"], seq[index+1]["t"]]
                                         for arm, (seq, _) in stages.items()},
                   blocked_from_s=wait_start, resumed_at_s=after["t"], first_yard_start_s=first_start,
                   skipped_single_crane_decisions=len(options),
                   alternative_flow_counts=dict(Counter(r["flow"] for r in options)),
                   alternative_ship_counts=dict(Counter(r["ship"] for r in options if r["ship"])),
                   first_examples=options[:2],
                   pending_jobs={j: {arm: stages[arm][1][j] for arm in data} for j in pending})
    week.save(OUT / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("grpo", "gspo", "summarize"))
    action = parser.parse_args().action
    if action == "summarize":
        summarize()
    else:
        trace(action)
