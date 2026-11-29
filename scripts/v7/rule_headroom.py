"""YR-332-cb: one-step lookahead improvement over the classic shortest-job rule (no 24-minute promotion).

On a three-day development input the rule runs to the end. In each of 36 two-hour slots the first decision with one
crane and at least two real-work (SERVE) options becomes a decision point. A branch forces one other option at that
point and follows the rule everywhere else, to the end. The rule's own choice is the control run.
The simulator and rule are the frozen no-promotion copy (fa00b1f9); the rule's CentralResolver is wrapped so that it
only records, except at the one forced decision of a branch.

  prepare <load>                    build the 12,500-a-day input (3,500 and 7,500 reuse YR-332-cc's inputs)
  plain <load>                      the rule without the wrapper (equality check against `control`)
  control <load>                    the rule with the recording wrapper; writes the decision points
  branch <load> <slot> <alt>        force alternative <alt> (0..2) at decision point <slot>
  queue <load> [--workers N]        every pending branch of a load in parallel worker processes
  summarize                         costs per point and option, headroom statistics
"""
import argparse
from dataclasses import replace
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[2]
FROZEN = REPO.parent / "yr332-flat-fa00b1f9"
SIM_COMMIT = "fa00b1f9eb422fecd26c87f877aa087ede8ea4fa"
sys.path[:0] = [str(FROZEN / "scripts/v7"), str(FROZEN / "src")]

import torch  # noqa: E402
from joint_turnaround_preflight import read, save as _save  # noqa: E402
from month_crane_input import build  # noqa: E402
from month_crane_replay import run  # noqa: E402
from yard_rl.v7.ppo.continuous import make_plan  # noqa: E402
from yard_rl.v7.stage.month import DAY_S  # noqa: E402
from yard_rl.v7.stage.seed_bundle import file_sha256  # noqa: E402
from yard_rl.v7.world.contract.schema import CandidateKind  # noqa: E402
from yard_rl.v7.world.integrated.resolver import CentralResolver  # noqa: E402

CACHE = REPO / "build/yr332_joint_turnaround"
ROOT = CACHE / "rule-headroom"
OUT = REPO / "outputs/reports/yr332_rule_headroom"
INPUTS = {3500: CACHE / "flat-dispatch-pairs/3500", 7500: CACHE / "flat-dispatch-pairs/7500", 12500: ROOT / "input-12500"}
SEEDS = {3500: 9929824, 7500: 9930825, 12500: 9931826}
SLOT_S, SLOTS, OPTIONS, VESSEL_WEIGHT = 7200., 36, 4, 67.
WINDOWS_H = (0.5, 3.)

STATE = dict(target=None, alt=None, control=None, counter=0, prefix=hashlib.sha256(), events={}, forced=None)


def save(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    _save(Path(path), data)
_original_resolve = CentralResolver.resolve


def _recording_resolve(self, sim, decision, generated):
    resolution = _original_resolve(self, sim, decision, generated)
    index, previous = STATE["counter"], STATE["prefix"].hexdigest()
    STATE["counter"] += 1
    slot = int(sim.clock // SLOT_S)
    if slot < SLOTS and slot not in STATE["events"] and len(decision.crane_ids) == 1:
        crane = decision.crane_ids[0]
        serve = [g for g in generated[crane].items if g.feasible and g.kind == CandidateKind.SERVE]
        if len(serve) >= 2:
            ordered = sorted(serve, key=lambda g: (g.plan.duration_s, g.job_ref.job_id))[:OPTIONS]
            chosen = resolution.resolutions[0].chosen_candidate_id
            alternatives = [g for g in ordered if g.candidate_id != chosen][:OPTIONS - 1]
            event = dict(slot=slot, decision=index, t=sim.clock, block=sim.profile.block.block_id, crane=crane,
                         prefix=previous, serve_options=len(serve), chosen=chosen,
                         chosen_is_shortest=chosen == ordered[0].candidate_id,
                         chosen_job=None, chosen_duration_s=None,
                         alternatives=[dict(candidate=g.candidate_id, job=g.job_ref.job_id, token=g.job_ref.token,
                                            duration_s=g.plan.duration_s, vessel=bool(g.job_ref.is_vessel),
                                            external=bool(g.job_ref.is_external)) for g in alternatives])
            picked = generated[crane].items[chosen] if chosen is not None else None
            if picked is not None and picked.job_ref is not None:
                event.update(chosen_job=picked.job_ref.job_id, chosen_duration_s=picked.plan.duration_s,
                             chosen_vessel=bool(picked.job_ref.is_vessel))
            STATE["events"][slot] = event
            if STATE["target"] == slot:
                reference = STATE["control"]
                if {k: event[k] for k in ("decision", "t", "prefix", "chosen", "alternatives")} != \
                        {k: reference[k] for k in ("decision", "t", "prefix", "chosen", "alternatives")}:
                    raise RuntimeError("The branch did not reach the control's decision point unchanged")
                gc = alternatives[STATE["alt"]]
                if set(sim.dry_run_commit({crane: gc.job_ref}).plans) != {crane}:
                    raise RuntimeError("The forced option is not feasible on its own")
                selected = replace(resolution.resolutions[0], action=CandidateKind.SERVE, chosen_candidate_id=gc.candidate_id,
                                   chosen_token=gc.job_ref.token, yield_reason=None,
                                   tiebreak_key=("forced", gc.candidate_id))
                resolution = replace(resolution, resolutions=(selected,))
                STATE["forced"] = dict(slot=slot, alt=STATE["alt"], job=gc.job_ref.job_id, duration_s=gc.plan.duration_s)
    STATE["prefix"].update(json.dumps([round(sim.clock, 6), resolution.digest()]).encode() + b"\n")
    return resolution


def verify():
    commit = subprocess.check_output(["git", "-C", FROZEN, "rev-parse", "HEAD"], text=True).strip()
    if commit != SIM_COMMIT:
        raise RuntimeError(f"Frozen simulator is at {commit}")
    subprocess.run(["git", "-C", FROZEN, "diff", "--quiet", "HEAD", "--", "src", "scripts/v7"], check=True)


def prepare(load):
    base = INPUTS[load]
    if load != 12500:
        if not (base / "input.json").is_file():
            raise FileNotFoundError(base / "input.json")
        return
    base.mkdir(parents=True, exist_ok=True)
    days = make_plan(SEEDS[load], 3, load)
    manifest = base / "input.json.gz"
    with TemporaryDirectory(dir=base) as tmp:
        path = Path(tmp) / manifest.name
        stamp = build(SEEDS[load], days, path)
        if manifest.exists():
            assert file_sha256(manifest) == stamp["sha256"]
        else:
            path.replace(manifest)
    save(base / "input.json", dict(**stamp, seed=SEEDS[load], days=[d.as_dict() for d in days]))


def ledger_costs(folder, t=None):
    trucks = [json.loads(x) for x in gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8")]
    ships = json.loads((folder / "ships.json").read_text(encoding="utf8"))
    out = dict(trucks=len(trucks), ships=len(ships),
               truck_minutes=math.fsum(r["seconds"] for r in trucks) / 60,
               ship_minutes=math.fsum(s["seconds"] for s in ships) / 60)
    out["weighted"] = out["truck_minutes"] + VESSEL_WEIGHT * out["ship_minutes"]
    if t is not None:
        for h in WINDOWS_H:
            end = t + 3600 * h
            tm = math.fsum(max(0., min(r["finish"], end) - max(r["gate"], t)) for r in trucks) / 60
            sm = math.fsum(max(0., min(s["finish"], end) - max(s["start"], t)) for s in ships) / 60
            out[f"window_{h:g}h"] = tm + VESSEL_WEIGHT * sm
    return out


def replay(load, name, *, record=True):
    base = INPUTS[load]
    folder = ROOT / str(load) / name
    if record:
        CentralResolver.resolve = _recording_resolve
    started = time.monotonic()
    result = run("SPT_UNGUARDED", False, info_path=base / "input.json", manifest_dir=base, folder=folder)
    if not result["complete"]:
        raise RuntimeError(f"{load}/{name} left work unfinished")
    return folder, time.monotonic() - started


def control(load):
    folder, seconds = replay(load, "control")
    events = {str(k): v for k, v in sorted(STATE["events"].items())}
    save(OUT / str(load) / "control-events.json", dict(load=load, input_sha256=read(INPUTS[load] / "input.json")["sha256"],
                                                      decisions=STATE["counter"], seconds=seconds, events=events))
    save(OUT / str(load) / "runs" / "control.json", dict(name="control", seconds=seconds, **ledger_costs(folder)))


def plain(load):
    folder, seconds = replay(load, "plain", record=False)
    control_folder = ROOT / str(load) / "control"
    # gzip headers carry a write time, so compare the ledger contents.
    same = (gzip.open(folder / "trucks.jsonl.gz", "rb").read() == gzip.open(control_folder / "trucks.jsonl.gz", "rb").read()
            and (folder / "ships.json").read_bytes() == (control_folder / "ships.json").read_bytes())
    save(OUT / str(load) / "plain-check.json", dict(identical_to_control=same, seconds=seconds))
    if not same:
        raise RuntimeError("The recording wrapper changed the rule's ledgers")


def branch(load, slot, alt):
    reference = read(OUT / str(load) / "control-events.json")["events"][str(slot)]
    if alt >= len(reference["alternatives"]):
        raise ValueError("No such alternative at this point")
    STATE.update(target=slot, alt=alt, control=reference)
    name = f"s{slot:02d}-a{alt}"
    folder, seconds = replay(load, name)
    if STATE["forced"] is None:
        raise RuntimeError("The branch never reached its decision point")
    save(OUT / str(load) / "runs" / f"{name}.json", dict(name=name, slot=slot, alt=alt, seconds=seconds, forced=STATE["forced"],
                                                         **ledger_costs(folder, reference["t"])))


def pool(commands, workers):
    """Run (name, args) commands in parallel worker processes; return the names that failed."""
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


def branch_commands(load):
    events = read(OUT / str(load) / "control-events.json")["events"]
    return [(f"{load}/s{int(s):02d}-a{a}", ["branch", str(load), s, str(a)], ROOT / str(load) / "logs" / f"s{int(s):02d}-a{a}.log")
            for s, e in events.items() for a in range(len(e["alternatives"]))
            if not (OUT / str(load) / "runs" / f"s{int(s):02d}-a{a}.json").exists()]


def queue(load, workers):
    failed = pool(branch_commands(load), workers)
    print(time.strftime("%H:%M:%S"), f"queue {load} done, failed {failed}", flush=True)


def run_all(workers):
    """Controls (and the plain-rule check on the calm input), then every branch of every load, then the summary."""
    first = [(f"{load}/control", ["control", str(load)], ROOT / str(load) / "logs" / "control.log")
             for load in INPUTS if not (OUT / str(load) / "control-events.json").exists()]
    if not (OUT / "3500" / "plain-check.json").exists() or not read(OUT / "3500" / "plain-check.json")["identical_to_control"]:
        first.append(("3500/plain", ["plain", "3500"], ROOT / "3500" / "logs" / "plain.log"))
    failed = pool(first, workers)
    if failed:
        raise RuntimeError(f"Control runs failed: {failed}")
    commands = [c for load in sorted(INPUTS, reverse=True) for c in branch_commands(load)]   # longest first
    print(time.strftime("%H:%M:%S"), f"{len(commands)} branches pending", flush=True)
    failed = pool(commands, workers)
    print(time.strftime("%H:%M:%S"), f"branches done, failed {failed}", flush=True)
    summarize()


def summarize():
    """Pre-registered headroom statistics per load, plus descriptive extras (alternative spread, 30-minute/3-hour windows)."""
    report = {}
    for load in INPUTS:
        folder = OUT / str(load)
        if not (folder / "control-events.json").exists():
            continue
        events = read(folder / "control-events.json")["events"]
        base = read(folder / "runs" / "control.json")
        rows = []
        for s, e in events.items():
            costs = {}
            for a in range(len(e["alternatives"])):
                path = folder / "runs" / f"s{int(s):02d}-a{a}.json"
                if path.exists():
                    costs[a] = read(path)
            if len(costs) != len(e["alternatives"]):
                continue
            ref = ledger_costs(ROOT / str(load) / "control", e["t"])
            best = min(costs, key=lambda a: costs[a]["weighted"])
            final = [ref["weighted"]] + [costs[a]["weighted"] for a in sorted(costs)]
            final_best = min(range(len(final)), key=final.__getitem__)     # 0 = the rule's own choice
            windows = {}
            for h in WINDOWS_H:
                key = f"window_{h:g}h"
                win = [ref[key]] + [costs[a][key] for a in sorted(costs)]
                windows[f"{h:g}h"] = dict(rule_best=min(range(len(win)), key=win.__getitem__) == 0,
                                          same_best_as_final=min(range(len(win)), key=win.__getitem__) == final_best,
                                          alt_minus_rule=[x - win[0] for x in win[1:]])
            rows.append(dict(slot=int(s), t=e["t"], block=e["block"], options=e["serve_options"],
                             rule_is_shortest=e["chosen_is_shortest"], rule_vessel=e.get("chosen_vessel"),
                             gain_final=ref["weighted"] - costs[best]["weighted"],
                             gain_window={f"{h:g}h": ref[f"window_{h:g}h"] - min(c[f"window_{h:g}h"] for c in costs.values())
                                          for h in WINDOWS_H},
                             best_alt_vessel=e["alternatives"][best]["vessel"],
                             alt_minus_rule=[c["weighted"] - ref["weighted"] for c in costs.values()],
                             alt_ship_changed=sum(abs(c["ship_minutes"] - base["ship_minutes"]) > 1e-6 for c in costs.values()),
                             windows=windows))
        gains = sorted(r["gain_final"] for r in rows)
        diffs = sorted(d for r in rows for d in r["alt_minus_rule"])
        n, m = len(gains), len(diffs)
        report[str(load)] = dict(
            points=n, control_weighted=base["weighted"], control_truck_minutes=base["truck_minutes"],
            control_ship_minutes=base["ship_minutes"], control_trucks=base["trucks"], control_ships=base["ships"],
            rule_best_share=sum(g <= 1e-6 for g in gains) / n if n else None,
            # If one decision's alternatives were interchangeable draws, the rule would be best with chance 1/(options).
            rule_best_share_if_interchangeable=sum(1 / (1 + len(r["alt_minus_rule"])) for r in rows) / n if n else None,
            gain_median=gains[n // 2] if n else None, gain_mean=sum(gains) / n if n else None,
            gain_p90=gains[min(n - 1, int(.9 * n))] if n else None,
            gain_mean_percent_of_total=100 * (sum(gains) / n) / base["weighted"] if n else None,
            realizable_gain_mean=sum(max(0., g) for g in gains) / n if n else None,
            realizable_gain_percent_of_total=100 * sum(max(0., g) for g in gains) / n / base["weighted"] if n else None,
            alternatives=dict(
                count=m, better_share=sum(d < -1e-6 for d in diffs) / m if m else None,
                median=diffs[m // 2] if m else None, mean=sum(diffs) / m if m else None,
                abs_median=sorted(abs(d) for d in diffs)[m // 2] if m else None,
                ship_changed_share=sum(r["alt_ship_changed"] for r in rows) / m if m else None),
            windows={f"{h:g}h": dict(
                rule_best_share=sum(r["windows"][f"{h:g}h"]["rule_best"] for r in rows) / n if n else None,
                same_best_as_final_share=sum(r["windows"][f"{h:g}h"]["same_best_as_final"] for r in rows) / n if n else None,
                alt_better_share=(sum(d < -1e-6 for r in rows for d in r["windows"][f"{h:g}h"]["alt_minus_rule"]) / m) if m else None,
                alt_minus_rule_median=(sorted(d for r in rows for d in r["windows"][f"{h:g}h"]["alt_minus_rule"])[m // 2]) if m else None)
                for h in WINDOWS_H},
            rows=rows)
    save(OUT / "summary.json", report)
    for load, r in report.items():
        if r["points"]:
            print(f"{load}: points {r['points']}, rule best {100*r['rule_best_share']:.1f}% "
                  f"(interchangeable {100*r['rule_best_share_if_interchangeable']:.1f}%), gain median {r['gain_median']:.1f} "
                  f"mean {r['gain_mean']:.1f} p90 {r['gain_p90']:.1f} weighted minutes ({r['gain_mean_percent_of_total']:.4f}% of total), "
                  f"alternatives better {100*r['alternatives']['better_share']:.1f}%, |alt-rule| median {r['alternatives']['abs_median']:.1f}, "
                  + ", ".join(f"{h}: rule best {100*w['rule_best_share']:.1f}% same-as-final {100*w['same_best_as_final_share']:.1f}%"
                              for h, w in r["windows"].items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "plain", "control", "branch", "queue", "summarize", "all"])
    parser.add_argument("load", type=int, nargs="?", choices=sorted(INPUTS))
    parser.add_argument("slot", type=int, nargs="?")
    parser.add_argument("alt", type=int, nargs="?")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    verify()
    torch.set_num_threads(1)
    if args.command == "summarize":
        summarize()
    elif args.command == "all":
        run_all(args.workers)
    elif args.command == "prepare":
        prepare(args.load)
    elif args.command == "plain":
        plain(args.load)
    elif args.command == "control":
        control(args.load)
    elif args.command == "branch":
        branch(args.load, args.slot, args.alt)
    else:
        queue(args.load, args.workers)
