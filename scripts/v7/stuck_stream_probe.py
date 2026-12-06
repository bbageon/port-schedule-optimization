"""YR-332-cv probe: why do some quay-crane streams never finish in the cr reserved months?

Replays one reserved month with the frozen r1 policy (same settings as the cr final runs) up to a chosen
midnight, then dumps the state of the named streams: the vessel process, the block's discharge pipeline,
the transfer fleet, the stream's open yard jobs and, for load jobs, where each target box is and whether
it was ever produced. Read-only diagnosis: no training, no verdict.

    python scripts/v7/stuck_stream_probe.py 12904901 32
    python scripts/v7/stuck_stream_probe.py 13005001 24
"""
from __future__ import annotations

import collections
import gzip
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import es_replication as er  # noqa: E402  (patches the es_training globals for r1)
import joint_es_training as jes  # noqa: E402
import month_crane_replay as mcr  # noqa: E402

OUT = Path("outputs/reports/yr332_unfinishable_ship")
SHIPS = {12904901: "D29-L1", 13005001: "D19-M1"}


def streams_of(month):
    doc = json.load(gzip.open(er.ROOT / "final" / str(month) / "month.json.gz", "rt", encoding="utf8"))
    rows = [r for d in doc["vessels_by_day"].values() for r in d if r["ship"] == SHIPS[month]]
    return {r["key"]: r for r in rows}


def slot_check(sim, jobs):
    """Why a released store cannot be placed: free room by stack size class and find_slot per crane."""
    stk, geom = sim.stacks, sim.stacks.geom
    free = collections.Counter()
    bays = sorted({b for cid in sim.fleet.ids() for b in range(sim.fleet.spec(cid).service_bay_min,
                                                                sim.fleet.spec(cid).service_bay_max + 1)})
    for bay in bays:
        for row in range(1, geom.row_count + 1):
            pile = stk._stacks.get((bay, row), [])
            if len(pile) < geom.tier_max:
                kind = "empty" if not pile else str(stk.containers[pile[0]].size)
                free[kind] += geom.tier_max - len(pile)
    out = dict(containers=len(stk.containers), free_by_stack=dict(free), checks=[])
    for j in jobs:
        if str(j.status).endswith("RELEASED") and getattr(j, "inbound_size", None) is not None:
            out["checks"].append(dict(job=j.job_id, size=str(j.inbound_size), slot_by_crane={
                cid: stk.find_slot(j.inbound_size, sim.fleet.spec(cid), 1.0, 1.0) for cid in sim.fleet.ids()}))
    return out


def dump_stream(terminal, key, row):
    sim = terminal.blocks[row["block"]]
    v = sim.vessels.get(key)
    out = dict(key=key, block=row["block"], work=row["work"], moves=row["moves"])
    if v is None:
        out["vessel"] = "retired (finished)"
        return out
    out["vessel"] = dict(started=v.started, done=v.done, remaining_moves=v.remaining_moves,
                         buffer_level=v.buffer_level, sts_blocked_since_day=None if v.sts_blocked_since_s is None
                         else round(v.sts_blocked_since_s / 86400, 3))
    out["block_pipeline"] = dict(sim._discharge_pipeline)
    out["handover_cap"] = sim.yard_handover_cap
    out["transfer"] = dict(pending=[vid for _, vid in sim.transfer.pending],
                           busy_until_day=[round(t / 86400, 3) for t in sim.transfer.busy_until])
    prefix = f"{row['block']}:J-{key}-"
    jobs = [j for jid, j in sim.jobs.items() if jid.startswith(prefix)]
    out["open_jobs"] = dict(collections.Counter(str(j.status) for j in jobs))
    examples = []
    for j in sorted(jobs, key=lambda j: j.job_id)[:12]:
        e = dict(job=j.job_id, status=str(j.status), release_day=round(j.release_time / 86400, 3),
                 target=j.target_container)
        c = j.target_container
        if c is not None:
            e.update(planned_block=terminal.locations.get(c), produced=c in terminal.ready_times,
                     produced_day=None if c not in terminal.ready_times else round(terminal.ready_times[c] / 86400, 3),
                     exited=c in terminal.exit_times, in_block_stack=c in sim.stacks.containers,
                     holder=[b for b, s in terminal.blocks.items() if c in s.stacks.containers],
                     source=terminal.sources.get(c, {}).get("source_job"))
        examples.append(e)
    out["open_job_examples"] = examples
    if row["work"] == "DISCHARGE":
        out["slot_check"] = slot_check(sim, jobs)   # added 12/07 after the first 12904901 dump
    if row["work"] == "LOAD":
        missing = [c for c in row["targets"] if c not in terminal.ready_times and c not in terminal.exit_times]
        out["targets_never_produced"] = len(missing)
        out["targets_never_produced_sources"] = dict(collections.Counter(
            (terminal.sources.get(c, {}).get("source_job") or "?").rsplit("-", 1)[0] for c in missing))
        out["targets_exited"] = sum(c in terminal.exit_times for c in row["targets"])
    return out


def main(month, stop_day):
    torch.set_num_threads(1)
    folder = er.ROOT / "final" / str(month)
    info = json.loads((folder / "input.json").read_text(encoding="utf8"))
    captured = {}
    original = mcr.initial_world

    def capture(*args, **kwargs):
        captured["terminal"] = original(*args, **kwargs)
        return captured["terminal"]

    mcr.initial_world = capture
    limit = lambda day: float("inf") if day < stop_day else -1  # noqa: E731  stop at that midnight
    jes.replay(limit, "trained", info_path=folder / "input.json", manifest_dir=folder,
               checkpoint=er.est.checkpoint_path(er.est.GENERATIONS),
               folder=er.ROOT / "probe" / f"{month}-rep", stochastic=False,
               horizon=len(info["days"]) * jes.DAY_S, resolver_factory=jes.NoWaitPromotionResolver,
               inference_device="cpu")
    terminal = captured["terminal"]
    report = dict(month=month, stop_day=stop_day, policy="r1 g16 (cr replication)",
                  cargo=terminal.cargo_report(),
                  streams=[dump_stream(terminal, k, r) for k, r in sorted(streams_of(month).items())])
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{month}-day{stop_day}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf8")
    print(path)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
