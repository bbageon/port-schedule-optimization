"""Read actual actor inputs at the 185 D01-M1 opportunities, or change only the first action."""
import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from trace_weekly_ship import HOME, OUT, SHIP, STREAM, ShipFinished, week


def check(mode):
    gt = week.gt
    torch = gt.torch
    torch.set_num_threads(1)
    plan = week.read(week.REG)
    control = week.read(OUT / "summary.json")
    baseline = control["finishes"]["gspo"]
    pending = set(control["pending_jobs"])
    with gzip.open(OUT / "gspo.jsonl.gz", "rt", encoding="utf8") as stream:
        records = map(json.loads, stream)
        cases = {(r["t"], r["crane"]): r for r in records if r["kind"] == "dispatch" and r["bid"] == HOME
                 and r["n_cranes"] == 1 and control["blocked_from_s"] <= r["t"] < control["first_yard_start_s"]
                 and pending.intersection(r["offered"])}
    assert len(cases) == control["skipped_single_crane_decisions"]
    if mode == "one-action":
        first = min(cases)
        cases = {first: cases[first]}
    model = week.model("gspo", plan)
    assert week.sha(model) == baseline["checkpoint"] and week.read(week.INFO)["sha256"] == baseline["manifest"]
    others = {a: gt.ct.mcr.restore(week.model(a, plan), device="cpu")[0].eval() for a in ("grpo", "start")}
    resolver = gt.ct.est.NoWaitPromotionResolver
    original = resolver.resolve
    reports = []
    ends = {}

    def decide(self, sim, decision, groups):
        cranes = decision.crane_ids
        if sim.cargo_bid != HOME or len(cranes) != 1 or (sim.clock, cranes[0]) not in cases:
            return original(self, sim, decision, groups)
        known = cases[sim.clock, cranes[0]]
        feasible = [g for g in groups[cranes[0]].items if g.feasible]
        legal = [i for i, g in enumerate(feasible) if g.kind.value == "SERVE" and g.job_ref]
        ids = {i: feasible[i].job_ref.job_id for i in legal}
        targets = [i for i in legal if ids[i] in pending]
        assert {ids[i] for i in targets} == pending.intersection(known["offered"])
        v = sim.vessels[STREAM]
        assert v.sts_blocked_since_s is not None and v.buffer_level == 0 and v.remaining_moves == 3
        report = dict(t=sim.clock, crane=cranes[0], original_job=known["job"],
                      other_cranes_done=all(s.done for s in gt.ct.smf.registry[SHIP] if s is not v))

        def audit_scores(net, args, result):
            batch, = args
            logits, value = result
            assert batch[3][0].sum().item() == len(feasible)
            report["target_margin_minutes"] = {
                ids[i]: float(batch[0][0, i, gt.ct.smf.SLOT]) * gt.ct.smf.UNIT_MIN for i in targets}
            scores = {"gspo": logits[0], **{a: other(batch)[0][0] for a, other in others.items()}}
            report["models"] = {}
            for a, values in scores.items():
                assert torch.isfinite(values[legal]).all()
                winner = legal[int(values[legal].argmax())]
                best = targets[int(values[targets].argmax())]
                report["models"][a] = dict(winner=ids[winner], winner_score=float(values[winner]),
                                            best_target=ids[best], best_target_score=float(values[best]))
            assert report["models"]["gspo"]["winner"] == known["job"]
            if mode == "one-action":
                assert len(targets) == 1 and not reports
                adjusted = logits.clone()
                adjusted[0, targets[0]] = logits[0, legal].max() + 1.0
                return adjusted, value

        with self.net.register_forward_hook(audit_scores):
            result = original(self, sim, decision, groups)
        report["executed"] = result.resolutions[0].chosen_token
        assert report["executed"] == (ids[targets[0]] if mode == "one-action" else known["job"])
        reports.append(report)
        return result

    observe = resolver.observe_global_epoch

    def observe_finish(self, terminal, t):
        observe(self, terminal, t)
        for v in gt.ct.smf.registry.get(SHIP, ()):
            if v.done:
                ends[v.vessel_id] = v.truth.actual_completion_s
        if ends.keys() == baseline["streams"].keys():
            raise ShipFinished

    with patch.object(resolver, "resolve", decide), patch.object(resolver, "observe_global_epoch", observe_finish):
        try:
            with TemporaryDirectory() as folder:
                gt.replay(Path(folder), model, week.INFO, week.INPUT, None, gt.ct.est.pls.HORIZON)
        except ShipFinished:
            pass
    assert {(r["t"], r["crane"]) for r in reports} == cases.keys() and len(reports) == len(cases)
    assert ends.keys() == baseline["streams"].keys()
    if mode == "same-states":
        assert ends == baseline["streams"]
    summary = dict(mode=mode, manifest=baseline["manifest"], gspo=baseline["checkpoint"],
                   comparison_models={a: week.sha(week.model(a, plan)) for a in others},
                   decisions=len(reports), pick_pending={a: sum(r["models"][a]["winner"] in pending for r in reports)
                                                        for a in ("gspo", "grpo", "start")},
                   other_cranes_done=sum(r["other_cranes_done"] for r in reports),
                   zero_margin=sum(max(r["target_margin_minutes"].values()) == 0 for r in reports),
                   all_other_cranes_done_zero=sum(r["other_cranes_done"] and
                                                  max(r["target_margin_minutes"].values()) == 0 for r in reports),
                   finishes=ends, delta_ship_minutes=(max(ends.values()) - baseline["t"])/60)
    week.save(OUT / f"{mode}.json", dict(summary=summary, decisions=reports))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("same-states", "one-action"))
    check(parser.parse_args().mode)
