"""Compare actual and estimated training targets on the fixed paired development replays."""
from collections import Counter, defaultdict
import gzip
import json
import math
from statistics import median

from flat_dispatch_pairs import CACHE, FLAT, MODEL, REPO, ROOT, file_sha256, read, torch, verify
from recover_dispatch_pair_states import REPORT, STATES
from joint_turnaround_preflight import save
from joint_turnaround_train import decode
from value_horizon import Discounted
from value_stability import restore
from yard_rl.v7.crane.actor_critic import pack_states
from yard_rl.v7.reward.joint_turnaround import JointTurnaroundClock, VESSEL_TIME_WEIGHT


HOUR = REPO / "outputs/reports/yr332_one_hour_flat"
OUT = REPORT / "rankings"
VALUE_SCALE = 1000.


def checkpoints():
    models, hashes = {}, {}
    for name, path, fit in (
        ("flat_final", MODEL, FLAT / "training/fit-3.json"),
        *((f"hour_{i}", CACHE / f"one-hour-flat/models/update-{i}.pt", HOUR / f"training/fit-{i}.json")
          for i in (2, 3)),
    ):
        hashes[name] = file_sha256(path)
        assert hashes[name] == read(fit)["checkpoint_sha256"]
        models[name] = restore(path)[0].eval()
    settings = read(HOUR / "registration.json")["settings"]
    assert settings["learning_unit_minutes"] == VALUE_SCALE and settings["discount_hours"] == 1
    assert settings["successor_after_s"] == 1800
    return models, hashes


def block_intervals(folder, event, jobs, call_blocks):
    block = event["block"]
    with gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8") as f:
        trucks = [(r["gate"], r["finish"]) for r in map(json.loads, f) if jobs[r["job"]] == block]
    calls, open_calls = [], []
    for ship in read(folder / "ships.json"):
        own = [t for b,t in zip(call_blocks[ship["ship"]], ship["stream_finishes"]) if b == block]
        if own:
            interval = ship["start"], ship["finish"]
            calls.append(interval)
            if max(own) > event["t"]:
                open_calls.append(interval)
    return trucks, calls, open_calls


def actual_discounted(trucks, calls, t, end):
    def integral(rows):
        return 60 * math.fsum(math.exp(-(max(start,t)-t)/3600) * -math.expm1(-(min(finish,end)-max(start,t))/3600)
                              for start,finish in rows if min(finish,end) > max(start,t))
    return integral(trucks) + VESSEL_TIME_WEIGHT * integral(calls)


@torch.inference_mode()
def branch(folder, record, event, models, jobs, call_blocks):
    trucks, calls, open_calls = block_intervals(folder, event, jobs, call_blocks)
    clock = JointTurnaroundClock(trucks, open_calls)
    discounted = Discounted(JointTurnaroundClock(trucks, calls), 1.)
    t = event["t"]
    successor = record["successor"]
    until = math.inf if successor is None else successor["global_observation"]["decision_time"]
    assert until >= t + 1800
    decay = math.exp(-(until-t)/3600)
    observed = actual_discounted(trucks, calls, t, until)
    exact = discounted.at(t)
    tail = 0. if successor is None else discounted.at(until)
    assert abs(exact - observed - decay*tail) < 1e-6
    assert abs(actual_discounted(trucks, calls, t, math.inf)-exact) < 1e-6
    costs = dict(actual_30=clock.minutes_at(t+1800)-clock.minutes_at(t),
                 actual_60=clock.minutes_at(t+3600)-clock.minutes_at(t), exact_discount=exact)
    estimates = {}
    for name in ("hour_2", "hour_3"):
        value = 0.
        if successor is not None:
            assert successor["global_observation"]["decision_block"] == event["block"]
            state = pack_states([decode(successor).state])
            value = -VALUE_SCALE * float(models[name](state)[1].item())
        estimates[name] = value
        costs[name] = observed + decay*value
    return dict(successor_s=until if successor is not None else None, decay=decay,
                actual_prefix_cost=observed, exact_successor_cost=tail, predicted_successor_cost=estimates,
                costs=costs)


@torch.inference_mode()
def actor_scores(record, models):
    sample = decode(record["anchor"])
    state = pack_states([sample.state])
    legal = sample.masks[0]
    indices = record["indices"]
    data = {}
    for name in ("flat_final", "hour_3"):
        logits, value = models[name](state)
        scores = logits[0]
        pick = legal[int(scores[legal].argmax())]
        pair_margin = float(scores[indices["outbound"]].double() - scores[indices["inbound"]].double())
        data[name] = dict(out_minus_in_logit=pair_margin, greedy_index=pick,
                          greedy=next((flow for flow,i in indices.items() if pick == i), "other"))
        if name == "flat_final":
            assert pick == sample.choices[0] == indices["inbound"]
            assert abs(value.item()-sample.old_value) < 1e-5
    return data


def winner(saved, eps=1e-6):
    if abs(saved) <= eps:
        return "tie"
    return "outbound" if saved > 0 else "inbound"


def summarize(rows):
    summary = {}
    for method in rows[0]["winners"]:
        counts = Counter(r["winners"][method] for r in rows)
        correct = sum(r["winners"][method] == r["final"] for r in rows)
        summary[method] = dict(correct=correct, wrong=len(rows)-correct-counts["tie"],
                               ties=counts["tie"], outbound=counts["outbound"], inbound=counts["inbound"])
    switches = {}
    for method in ("hour_2", "hour_3"):
        pairs = Counter((r["winners"]["exact_discount"] == r["final"], r["winners"][method] == r["final"])
                        for r in rows)
        switches[method] = dict(both_right=pairs[True,True], right_to_wrong=pairs[True,False],
                                wrong_to_right=pairs[False,True], both_wrong=pairs[False,False],
                                median_abs_exact_gap_points=median(abs(r["saved"]["exact_discount"]) for r in rows),
                                median_abs_gap_error_points=median(abs(r["saved"][method]-r["saved"]["exact_discount"])
                                                                   for r in rows))
    return summary, switches


def main():
    verify()
    torch.set_num_threads(1)
    models, hashes = checkpoints()
    original = read(REPORT / "results.json")
    rows, archived = [], []
    for load, run_info in original["runs"].items():
        base = ROOT / load
        manifest = base / "input.json.gz"
        assert file_sha256(manifest) == run_info["manifest"]["sha256"]
        with gzip.open(manifest,"rt",encoding="utf8") as f:
            document = json.load(f)
        jobs = {r["job_id"]: r["block"] for r in document["schedule"]}
        call_blocks = defaultdict(list)
        for ships in document["vessels_by_day"].values():
            for ship in ships:
                call_blocks[ship["ship"]].append(ship["block"])
        for case in (c for c in original["cases"] if str(c["load"]) == load):
            slot, event = str(case["slot"]), case["event"]
            scores, states = {}, {}
            for flow, folder in (("inbound","control"), ("outbound",f"slot-{slot}")):
                record = read(STATES / load / folder / "states.json")[slot]
                states[flow] = record
                scores[flow] = branch(base / folder, record, event, models, jobs, call_blocks)
            assert states["inbound"]["anchor"] == states["outbound"]["anchor"]
            assert states["inbound"]["indices"] == states["outbound"]["indices"]
            saved = {k: v-scores["outbound"]["costs"][k] for k,v in scores["inbound"]["costs"].items()}
            assert abs(case["saved"]["block_30m"]["points"]-saved["actual_30"]) < 1e-6
            final = case["saved"]["terminal_final"]["points"]
            assert winner(final) != "tie"
            actors = actor_scores(states["inbound"], models)
            winners = {k: winner(v) for k,v in saved.items()}
            winners.update({name+"_actor": winner(a["out_minus_in_logit"], 0.) for name,a in actors.items()})
            rows.append(dict(load=case["load"], slot=case["slot"], event=event, final_points_saved=final,
                             final=winner(final), saved=saved, winners=winners, actors=actors, branches=scores))
            archived.append(dict(load=case["load"], slot=case["slot"], anchor=states["inbound"]["anchor"],
                                 indices=states["inbound"]["indices"],
                                 successors={f:r["successor"] for f,r in states.items()}))
    assert len(rows) == len(original["cases"]) == 11
    counts, switches = summarize(rows)
    OUT.mkdir(exist_ok=True)
    state_file = OUT / "states.json.gz"
    state_file.write_bytes(gzip.compress(json.dumps(archived, allow_nan=False).encode(), mtime=0))
    save(OUT/"scores.json", dict(original_sha256=file_sha256(REPORT/"results.json"),
         registration_sha256=file_sha256(HOUR/"registration.json"), checkpoints=hashes,
         states_sha256=file_sha256(state_file), cases=rows, counts=counts, switches=switches))


if __name__ == "__main__":
    main()
