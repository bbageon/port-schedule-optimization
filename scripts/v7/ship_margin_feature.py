"""YR-332-ct: the ship-slack input redefined to match the score (runtime patch; the frozen copy is not edited).

Old slot 3 (`vessel_slack_h`): planned completion - now - remaining work, clipped to +-2 h. The plan is twice the
pure work, so in contested moments it sat at +2 h 78-84% of the time (YR-332-cm) and the policy could not see
urgency. The score counts every ship minute, and a ship finishes with its last quay crane.

New slot 3 (same place, same size class as the old -2..+2): minutes until delaying this job starts to delay the
ship's finish, capped at 60 and written as minutes / 30 (0..2):
  (1) minutes until this quay crane stops if the yard sends nothing more
        load:      (boxes staged at the quay + boxes already sent to it) x cadence
        discharge: min(quay buffer room, block handover room) x cadence
        stopped:   0;   if the crane can finish without the yard again: no urgency (2)
  (2) + minutes this crane is ahead of the ship's slowest crane (projected finish without stalls)
Trucks, waits and other non-ship candidates get 2 (no ship urgency). Only current state is read: buffers, the
handover count, boxes in transit counted from transfer events that already happened, remaining moves of the
ship's cranes, planned cadence and start. No realised or future value is used.

install(mcr) patches crane_features everywhere it was imported, counts load boxes in transit per crane and keeps a
ship -> quay-crane registry when month_crane_replay injects ships. Call it only in processes that run the ct policy.
"""
from __future__ import annotations

import collections
import importlib
import math

SLOT = 3
CAP_MIN, UNIT_MIN = 60.0, 30.0
NO_URGENCY = CAP_MIN / UNIT_MIN
MODULES = ("yard_rl.v7.crane.features", "yard_rl.v7.crane.action_contract", "yard_rl.v7.crane.collect",
           "yard_rl.v7.crane.context", "yard_rl.v7.crane.on_policy", "yard_rl.v7.crane.policy")

registry: dict[str, list] = collections.defaultdict(list)
collector = None                     # set to a Collector to record decision steps (stage 2 check)
_installed = False
_LOAD = None                         # VesselWorkType.LOAD, bound by install()


def ship_of(stream_key: str) -> str:
    return stream_key.rsplit("-s", 1)[0]


def _projected_finish_s(v, now):
    until = 0.0 if v.started else max(0.0, float(v.plan.planned_start_s) - now)
    rem = max(0, v.remaining_moves) if v.started else int(v.plan.total_moves)
    return until, rem, until + rem * float(v.plan.sts_move_interval_s)


def margin_minutes(sim, v, now):
    """Minutes until delaying this crane's yard work starts to delay its ship; (minutes, stopped_and_slowest)."""
    if v.done:
        return CAP_MIN, False
    until, remaining, own = _projected_finish_s(v, now)
    cadence = float(v.plan.sts_move_interval_s)
    if v.sts_blocked_since_s is not None:
        stop_moves = 0
    elif v.work_type == _LOAD:
        stop_moves = v.buffer_level + getattr(sim, "_ct_in_transit", {}).get(v.vessel_id, 0)
    else:
        room = int(v.plan.quay_buffer_cap) - v.buffer_level
        if sim.yard_handover_cap is not None:
            room = min(room, int(sim.yard_handover_cap) - sum(sim._discharge_pipeline.values()))
        stop_moves = max(0, room)
    if remaining > 0 and stop_moves >= remaining:
        return CAP_MIN, False                      # finishes without needing the yard again
    slowest = own
    for w in registry.get(ship_of(v.vessel_id), ()):
        if w is not v and not w.done:
            slowest = max(slowest, _projected_finish_s(w, now)[2])
    lead_s = slowest - own
    minutes = (until + stop_moves * cadence + lead_s) / 60.0
    return min(CAP_MIN, minutes), v.sts_blocked_since_s is not None and lead_s <= 1e-9


class Collector:
    """Per decision step: does it hold ship and truck SERVE options, and the smallest old and new ship values."""

    def __init__(self):
        self.steps = {}
        self.stopped_slowest = 0
        self.stopped_slowest_zero = 0
        self.bad_values = 0

    def add(self, sim, crane_id, gc, ref, new, old, stopped_slowest):
        from yard_rl.v7.world.contract.schema import CandidateKind
        if not math.isfinite(new) or new < 0 or new > NO_URGENCY:
            self.bad_values += 1
        if ref is None or gc.kind != CandidateKind.SERVE:
            return
        step = self.steps.setdefault((id(sim), sim.clock, crane_id), [False, False, math.inf, math.inf])
        if ref.is_vessel:
            step[0] = True
            step[2] = min(step[2], new)
            step[3] = min(step[3], old)
            if stopped_slowest:
                self.stopped_slowest += 1
                self.stopped_slowest_zero += new == 0.0
        elif ref.is_external:
            step[1] = True

    def summary(self):
        contested = [s for s in self.steps.values() if s[0] and s[1]]
        n = len(contested)
        new_vals = sorted(s[2] for s in contested)

        def q(p):
            return None if not new_vals else new_vals[min(n - 1, int(p * n))]
        return dict(contested_steps=n, steps_with_ship_serve=sum(s[0] for s in self.steps.values()),
                    new_at_cap_share=None if not n else sum(s[2] >= NO_URGENCY for s in contested) / n,
                    old_at_cap_share=None if not n else sum(s[3] >= 2.0 for s in contested) / n,
                    new_quantiles_min={p: None if q(p) is None else q(p) * UNIT_MIN for p in (0.1, 0.25, 0.5, 0.75, 0.9)},
                    stopped_slowest_candidates=self.stopped_slowest,
                    stopped_slowest_zero_share=None if not self.stopped_slowest
                    else self.stopped_slowest_zero / self.stopped_slowest,
                    bad_values=self.bad_values)


def install(mcr):
    """Patch features, transfer counting and the ship registry in this process (idempotent)."""
    global _installed, _LOAD
    if _installed:
        return
    from yard_rl.v7.world.integrated.vessel import VesselWorkType as _kinds
    _LOAD = _kinds.LOAD
    features = importlib.import_module("yard_rl.v7.crane.features")
    original = features.crane_features

    def crane_features(sim, crane_id, gc, **kwargs):
        row = original(sim, crane_id, gc, **kwargs)
        ref = gc.job_ref
        value, stopped_slowest = NO_URGENCY, False
        if ref is not None and ref.is_vessel:
            j = sim.jobs.get(ref.job_id)
            vid = getattr(j, "vessel_id", None) if j is not None else None
            v = sim.vessels.get(vid) if vid else None
            if v is not None:
                minutes, stopped_slowest = margin_minutes(sim, v, sim.clock)
                value = minutes / UNIT_MIN
        old = row[SLOT]
        row[SLOT] = value
        if collector is not None:
            collector.add(sim, crane_id, gc, ref, value, old, stopped_slowest)
        return row

    for name in MODULES:
        module = importlib.import_module(name)
        if hasattr(module, "crane_features"):
            module.crane_features = crane_features

    engine = importlib.import_module("yard_rl.v7.world.integrated.engine")
    from yard_rl.v7.world.integrated.vessel import VesselWorkType
    base = engine.TerminalSimulator
    request, arrive = base._transfer_request, base._transfer_arrive

    def _transfer_request(self, vid):
        v = self.vessels.get(vid)
        if v is not None and v.work_type == VesselWorkType.LOAD:
            counts = self.__dict__.setdefault("_ct_in_transit", {})
            counts[vid] = counts.get(vid, 0) + 1
        return request(self, vid)

    def _transfer_arrive(self, vid):
        v = self.vessels.get(vid)
        if v is not None and v.work_type == VesselWorkType.LOAD:
            counts = self.__dict__.setdefault("_ct_in_transit", {})
            counts[vid] = max(0, counts.get(vid, 0) - 1)
        return arrive(self, vid)

    base._transfer_request, base._transfer_arrive = _transfer_request, _transfer_arrive

    inject = mcr.inject_vessel

    def inject_vessel(m, bid, row, **kwargs):
        out = inject(m, bid, row, **kwargs)
        registry[row["ship"]].append(m.blocks[bid].vessels[kwargs.get("key", row["key"])])
        return out

    mcr.inject_vessel = inject_vessel
    _installed = True
