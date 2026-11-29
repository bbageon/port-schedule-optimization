"""Recover the original branch and successor observations without altering dispatches."""
import argparse
from functools import partial
import gzip
import json

from flat_dispatch_pairs import DAY_S, FLAT, MODEL, ROOT, FirstDispatch, file_sha256, read, run, torch, verify
from joint_turnaround_train import encode


REPORT = FLAT / "dispatch-pairs"
STATES = ROOT / "score-states"


class StateRecorder(FirstDispatch):
    def __init__(self, *args, expected, **kwargs):
        super().__init__(*args, **kwargs)
        self.expected = expected
        self.records = {}

    def resolve(self, sim, decision, generated):
        block = self.global_block_ids[id(sim)]
        starts = [s for s,e in self.expected.items() if (e["block"], e["t"]) == (block, sim.clock)
                  and s not in self.records]
        due = [s for s,r in self.records.items() if r["successor"] is None and
               self.expected[s]["block"] == block and sim.clock >= self.expected[s]["t"] + 1800]
        self.collect = bool(starts or due)
        assignment = super().resolve(sim, decision, generated)
        self.collect = False
        if not self.samples:
            return assignment
        assert len(self.samples) == 1
        sample = self.samples.pop()
        observation = encode(sample, self.horizon)
        for s in due:
            self.records[s]["successor"] = observation
        for s in starts:
            e = self.expected[s]
            if int(s) not in self.events:
                continue
            assert self.events[int(s)] == e and len(sample.masks) == len(decision.crane_ids) == 1
            crane = decision.crane_ids[0]
            pairs = [g for g in generated[crane].items if g.feasible]
            ids = [g.job_ref.job_id if g.job_ref else None for g in pairs]
            legal = sample.masks[0]
            indices = {flow: next(i for i in legal if ids[i] == e[flow]) for flow in ("inbound","outbound")}
            assert sample.choices == [indices["inbound"]]
            self.records[s] = dict(anchor=observation, indices=indices, successor=None)
        return assignment


def recover(load, arm):
    verify()
    registered = read(REPORT / "results.json")
    base = ROOT / str(load)
    original = base / arm
    run_info = registered["runs"][str(load)]
    for name, sha in run_info["files"][arm].items():
        assert file_sha256(original / name) == sha
    expected = read(original / "events.json")
    slot = None if arm == "control" else int(arm.split("-")[1])
    factory = partial(StateRecorder, slot=slot, expected=expected)
    output = STATES / str(load) / arm
    result = run("trained", False, info_path=base / "input.json", manifest_dir=base, checkpoint=MODEL,
                 folder=output, horizon=30*DAY_S, resolver_factory=factory, inference_device="cpu")
    assert result["complete"] and read(output / "ships.json") == read(original / "ships.json")
    with gzip.open(output / "trucks.jsonl.gz", "rb") as a, gzip.open(original / "trucks.jsonl.gz", "rb") as b:
        assert a.read() == b.read()
    records = result["resolver"].records
    assert records.keys() == expected.keys()
    assert {str(k): v for k,v in result["resolver"].events.items()} == expected
    (output / "states.json").write_text(json.dumps(records, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("load", type=int, choices=(3500, 7500))
    parser.add_argument("arm", choices=["control", *(f"slot-{s}" for s in range(6))])
    args = parser.parse_args()
    torch.set_num_threads(1)
    recover(args.load, args.arm)
