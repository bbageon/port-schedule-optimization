"""First-dispatch intervention on two fixed development inputs, using the original flat simulator."""
import argparse
from dataclasses import replace
from functools import partial
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


REPO = Path(__file__).resolve().parents[2]
FROZEN = REPO.parent / "yr332-flat-fa00b1f9"
SIM_COMMIT = "fa00b1f9eb422fecd26c87f877aa087ede8ea4fa"
sys.path[:0] = [str(FROZEN / "scripts/v7"), str(FROZEN / "src")]

import torch
from joint_turnaround_preflight import read, save
from month_crane_input import build
from month_crane_replay import run
from yard_rl.v7.crane.no_wait_promotion import NoWaitPromotionResolver
from yard_rl.v7.ppo.continuous import make_plan
from yard_rl.v7.stage.month import DAY_S
from yard_rl.v7.stage.seed_bundle import file_sha256
from yard_rl.v7.world.contract.schema import CandidateKind


LOADS = {3500: 9929824, 7500: 9930825}
FLAT = REPO / "outputs/reports/yr332_gate_age_curve/flat"
CACHE = REPO / "build/yr332_joint_turnaround"
ROOT = CACHE / "flat-dispatch-pairs"
MODEL = CACHE / "gate-age/flat/models/update-3.pt"


def verify():
    commit = subprocess.check_output(["git", "-C", FROZEN, "rev-parse", "HEAD"], text=True).strip()
    assert commit == SIM_COMMIT
    subprocess.run(["git", "-C", FROZEN, "diff", "--quiet", "HEAD", "--", "src", "scripts/v7"], check=True)
    assert file_sha256(MODEL) == read(FLAT / "training/fit-3.json")["checkpoint_sha256"]


def prepare(load):
    base = ROOT / str(load)
    base.mkdir(parents=True, exist_ok=True)
    days = make_plan(LOADS[load], 3, load)
    manifest = base / "input.json.gz"
    with TemporaryDirectory(dir=base) as tmp:
        path = Path(tmp) / manifest.name
        stamp = build(LOADS[load], days, path)
        if manifest.exists():
            assert file_sha256(manifest) == stamp["sha256"]
        else:
            path.replace(manifest)
    save(base / "input.json", dict(**stamp, seed=LOADS[load], days=[d.as_dict() for d in days]))


def pair_candidates(sim, group, picked):
    services = [g for g in group.items if g.feasible and g.kind == CandidateKind.SERVE]
    if len(services) < 2 or any(not g.job_ref.is_external for g in services):
        return None
    if any(abs(min(sim.cum_wait(g.job_ref.job_id) / 3600, 2.) - .4) < 1e-7 for g in services):
        return None
    flows = {g.candidate_id: sim.jobs.get(g.job_ref.job_id).flow.value for g in services}
    inbound = [g for g in services if flows[g.candidate_id] == "GATE_IN"]
    outbound = [g for g in services if flows[g.candidate_id] == "GATE_OUT"]
    if not inbound or not outbound or flows.get(picked) != "GATE_IN":
        return None
    # The stored feature is float32 planned seconds / 3,600, saturated at one hour.
    times = torch.tensor([min(g.plan.duration_s / 3600, 1.) for g in services]).tolist()
    duration = {g.candidate_id: t for g, t in zip(services, times)}
    shortest = min(outbound, key=lambda g: duration[g.candidate_id])
    if duration[shortest.candidate_id] >= min(duration[g.candidate_id] for g in inbound):
        return None
    return group.items[picked], shortest, services


class FirstDispatch(NoWaitPromotionResolver):
    def __init__(self, *args, slot, **kwargs):
        super().__init__(*args, **kwargs)
        self.slot = slot
        self.events = {}
        self.prefix = hashlib.sha256()

    def resolve(self, sim, decision, generated):
        assignment = super().resolve(sim, decision, generated)
        block = self.global_block_ids[id(sim)]
        slot = int(sim.clock // (DAY_S / 2))
        previous = self.prefix.hexdigest()
        self.prefix.update(json.dumps([block, sim.clock, assignment.digest()]).encode() + b"\n")
        if slot >= 6 or slot in self.events or (self.slot is not None and slot != self.slot):
            return assignment
        if len(decision.crane_ids) != 1:
            return assignment
        crane = decision.crane_ids[0]
        options = pair_candidates(sim, generated[crane], self.last_assignment[crane])
        if options is None:
            return assignment
        inbound, outbound, services = options
        candidates = [(g.candidate_id, g.job_ref.token, g.plan.duration_s) for g in services]
        self.events[slot] = dict(block=block, t=sim.clock, crane=crane, prefix=previous,
                                 candidates_sha256=hashlib.sha256(json.dumps(candidates).encode()).hexdigest(),
                                 inbound=inbound.job_ref.job_id, outbound=outbound.job_ref.job_id,
                                 inbound_s=inbound.plan.duration_s, outbound_s=outbound.plan.duration_s)
        if self.slot is None:
            return assignment
        assert len(assignment.resolutions) == 1 and not assignment.contested and not assignment.mandatory_deferred
        assert set(sim.dry_run_commit({crane: outbound.job_ref}).plans) == {crane}
        self.last_assignment = {crane: outbound.candidate_id}
        selected = replace(assignment.resolutions[0], chosen_candidate_id=outbound.candidate_id,
                           chosen_token=outbound.job_ref.token, tiebreak_key=(1, 0, crane, outbound.candidate_id))
        return replace(assignment, resolutions=(selected,))


def replay(load, slot):
    base = ROOT / str(load)
    folder = base / ("control" if slot is None else f"slot-{slot}")
    result = run("trained", False, info_path=base / "input.json", manifest_dir=base, checkpoint=MODEL,
                 folder=folder, horizon=30*DAY_S, resolver_factory=partial(FirstDispatch, slot=slot),
                 inference_device="cpu")
    assert result["complete"] and len(result["trucks"]) == 3 * load
    save(folder / "events.json", result["resolver"].events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "replay"])
    parser.add_argument("load", type=int, choices=LOADS)
    parser.add_argument("--slot", type=int, choices=range(6))
    args = parser.parse_args()
    verify()
    torch.set_num_threads(1)
    if args.command == "prepare":
        prepare(args.load)
    else:
        replay(args.load, args.slot)
