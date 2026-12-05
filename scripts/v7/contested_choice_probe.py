"""YR-332-cm (12/05 addition): when a crane can serve either a vessel job or an external-truck job, does the policy change
its choice with the vessel slack and truck queue it sees, compared with the rule in the same state? Read-only replays.

Policies (greedy, as evaluated): YR-332-cj generation 16 (weighted), YR-332-cp final (ship guard), YR-332-cn final
(worse of two). Each replays the development month (12204201) with decision recording; nothing is learned, and the
replay must reproduce the stored month result exactly. For every recorded decision step whose legal options include a
vessel job and an external-truck job (both real moves) the step keeps: day, the policy's choice (vessel or truck), the
rule's choice in the same state (shortest planned duration, ties by candidate order: the rule-imitation label), the
smallest vessel slack among the vessel options (policy input, clipped at +-2 h), the truck queue input and the longest
truck wait among the truck options. Run with the frozen copy ../yr332-flat-fa00b1f9 as the working directory.

  run <policy> | analyze | all
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import es_training as est  # noqa: E402  (frozen copy first on sys.path)
import torch  # noqa: E402
import month_crane_replay  # noqa: E402
from joint_turnaround_train import setting  # noqa: E402
from yard_rl.v7.crane.no_wait_promotion import NoWaitPromotionResolver  # noqa: E402
from yard_rl.v7.stage.month import DAY_S  # noqa: E402
from yard_rl.v7.stage.seed_bundle import file_sha256  # noqa: E402

pls = est.pls
FROZEN, REPO = est.FROZEN, est.REPO
OUT = REPO / "outputs/reports/yr332_contested_choice"
ROOT = REPO / "build/yr332_joint_turnaround/contested-choice"
B = REPO / "build/yr332_joint_turnaround"
R = REPO / "outputs/reports"
POLICIES = {   # model, sha256, stored development-month record with truck_minutes / ship_minutes
    "cj": (B / "es-training/models/theta-16.pt", "8d8002bde31e14eb3fac782659419bb036b4d84668bae73bc96ec65b93e20e9a",
           R / "yr332_es_training/evaluation/es.json"),
    "cp": (B / "ship-guard-es/models/theta-16.pt", None, R / "yr332_ship_guard_es/evaluation/guard.json"),
    "cn": (B / "joint-es/models/theta-16.pt", None, R / "yr332_joint_es/evaluation/joint.json"),
}
SLACK_BINS = [("late 1h+", -9, -1), ("late 0-1h", -1, 0), ("spare 0-1h", 0, 1), ("spare 1-2h", 1, 1.999), ("cap (2h+)", 1.999, 9)]
QUEUE_BINS = [("0-4", 0, 5), ("5-9", 5, 10), ("10-19", 10, 20), ("20+", 20, 10 ** 6)]
CAP_SHARE_RULE = 0.5            # pre-registered: heavy-day cap share at or above this -> register one added input
save, read, note = est.save, est.read, est.note


def run_policy(name):
    model, sha, stored = POLICIES[name]
    expected = read(stored)
    if sha and file_sha256(model) != sha:
        raise ValueError(f"{name} checkpoint changed")
    cfg = setting(False)
    info = read(cfg["test"])
    loads = [d["load"] for d in info["days"]]
    started = time.monotonic()
    out = month_crane_replay.run("trained", False, info_path=cfg["test"], manifest_dir=cfg["manifests"], checkpoint=model,
                                 folder=ROOT / "runs" / name, stochastic=False, horizon=cfg["horizon"], target_scale=1e6,
                                 resolver_factory=NoWaitPromotionResolver, inference_device="cpu")
    costs = pls.costs(ROOT / "runs" / name)
    same = abs(costs["truck_minutes"] - expected["truck_minutes"]) < 1e-6 and abs(costs["ship_minutes"] - expected["ship_minutes"]) < 1e-6
    rows, steps = [], 0
    for s in out["resolver"].samples:
        f = s.state.features
        t = s.state.time_fraction * cfg["horizon"]
        day = int(t // DAY_S)
        for legal, pick in zip(s.masks, s.choices):
            steps += 1
            vessel = [i for i in legal if f[i, 0] == 1 and f[i, 1] == 1]
            truck = [i for i in legal if f[i, 0] == 0 and f[i, 1] == 1]
            if not vessel or not truck:
                continue
            rule = min(legal, key=lambda i: (float(f[i, 5]), i))
            rows.append(dict(day=day, load=loads[day] if day < len(loads) else None, t=round(t, 1),
                             policy_vessel=bool(f[pick, 0] == 1), rule_vessel=bool(f[rule, 0] == 1), same=pick == rule,
                             slack=round(min(float(f[i, 3]) for i in vessel), 4), queue=round(float(f[legal[0], 8]) * 10, 2),
                             truck_wait=round(max(float(f[i, 2]) for i in truck), 4), n_vessel=len(vessel), n_truck=len(truck)))
    path = OUT / f"{name}-contested.jsonl.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf8", newline="\n") as stream:
        for r in rows:
            stream.write(json.dumps(r, separators=(",", ":")) + "\n")
    save(OUT / f"{name}-run.json", dict(policy=name, model_sha256=file_sha256(model), seconds=time.monotonic() - started,
                                        complete=bool(out["complete"]), reproduces_stored_month=same, **costs,
                                        decision_samples=len(out["resolver"].samples), steps=steps, contested_steps=len(rows),
                                        rows_sha256=file_sha256(path)))
    if not same:
        raise ValueError(f"{name} replay differs from the stored development month")


def share(rows, key):
    return sum(r[key] for r in rows) / len(rows) if rows else None


def summary(rows):
    return dict(steps=len(rows), policy_vessel=share(rows, "policy_vessel"), rule_vessel=share(rows, "rule_vessel"),
                same_as_rule=share(rows, "same"), slack_at_cap=share([dict(x=r["slack"] >= 1.999) for r in rows], "x"))


def analyze():
    report = {}
    for name in POLICIES:
        rows = [json.loads(x) for x in gzip.open(OUT / f"{name}-contested.jsonl.gz", "rt", encoding="utf8")]
        by_load = defaultdict(list)
        for r in rows:
            by_load[r["load"]].append(r)
        heavy = [r for r in rows if r["load"] and r["load"] >= 12500]
        report[name] = dict(
            all=summary(rows), heavy_days=summary(heavy),
            by_load={str(k): summary(v) for k, v in sorted(by_load.items(), key=lambda kv: kv[0] or 0)},
            by_slack={label: summary([r for r in rows if lo <= r["slack"] < hi]) for label, lo, hi in SLACK_BINS},
            by_queue={label: summary([r for r in rows if lo <= r["queue"] < hi]) for label, lo, hi in QUEUE_BINS},
            heavy_by_slack={label: summary([r for r in heavy if lo <= r["slack"] < hi]) for label, lo, hi in SLACK_BINS})
    cap = report["cj"]["heavy_days"]["slack_at_cap"]
    decision = ("register one added vessel-urgency input (slack saturated on heavy days)" if cap is not None and cap >= CAP_SHARE_RULE
                else "no added-input task from this measurement")
    save(OUT / "summary.json", dict(definition=__doc__.strip().splitlines()[0], policies=report, cap_share_rule=CAP_SHARE_RULE,
                                    heavy_day_cap_share_cj=cap, decision=decision))
    for name, v in report.items():
        a, h = v["all"], v["heavy_days"]
        print(f"{name}: contested {a['steps']}, vessel chosen {a['policy_vessel']:.3f} (rule {a['rule_vessel']:.3f}), "
              f"same as rule {a['same_as_rule']:.3f}, slack at cap {a['slack_at_cap']:.3f} | heavy days: cap {h['slack_at_cap']:.3f}, "
              f"vessel {h['policy_vessel']:.3f} (rule {h['rule_vessel']:.3f})")
        print("   by slack:", {k: (x["steps"], None if x["policy_vessel"] is None else round(x["policy_vessel"], 3),
                                   None if x["rule_vessel"] is None else round(x["rule_vessel"], 3)) for k, x in v["by_slack"].items()})
    print("decision:", decision)


def run_all():
    procs = {}
    for name in POLICIES:
        if (OUT / f"{name}-run.json").exists():
            continue
        log = (ROOT / "logs" / f"{name}.log")
        log.parent.mkdir(parents=True, exist_ok=True)
        procs[name] = (subprocess.Popen([sys.executable, "-X", "utf8", __file__, "run", name], cwd=FROZEN,
                                        stdout=log.open("w", encoding="utf8"), stderr=subprocess.STDOUT), log)
    for name, (proc, log) in procs.items():
        if proc.wait():
            raise RuntimeError(f"Replay {name} failed; see {log}")
        note(f"{name} replay done")
    analyze()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "analyze", "all"])
    parser.add_argument("policy", nargs="?", choices=list(POLICIES))
    args = parser.parse_args()
    if args.command == "run":
        torch.set_num_threads(1)
        run_policy(args.policy)
    elif args.command == "analyze":
        analyze()
    else:
        run_all()
