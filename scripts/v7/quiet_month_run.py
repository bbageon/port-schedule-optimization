"""YR-332-ce: learn on quiet days — bx condition 2 with one change, the training month.

bx condition 2 (30-minute block time, no 24-minute promotion, GPU update, CPU inference) runs again with the same start
model, sampling and anchor seeds, 82,880 decisions a month, four months per update and four updates. Only the training
month differs: 30 days of 3,500 or 5,000 orders, drawn with the generator's own weights for those loads (even).
The registered development test month is unchanged and is judged on its quiet days (YR-332-ca step 1).
A quiet development test month with a new seed adds a secondary comparison of the new model, bx condition 2 and the
classic rule. Both quiet months are built twice (they must agree) from seeds that appear nowhere in the repository.

  inputs          build the two quiet months
  check           replay bx condition 2's first rollout with this code; it must equal the stored record
  evaluate NAME   rule | bx_flat | quiet_flat on the quiet test month
  campaign        short_window_train.py train-campaign --gate-age flat --quiet-month (GPU update, CPU inference)
  all             check and the two baselines alongside the campaign, then the new model on the quiet test month
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = Path("outputs/reports/yr332_quiet_month")
CACHE = Path("build/yr332_joint_turnaround")
INFO = {"train": OUT / "train-input.json", "test": OUT / "test-input.json"}
CANDIDATES = {"train": (13104101, 13114101, 13124101), "test": (13204201, 13214201, 13224201)}
QUIET_WEIGHTS = ((3500, 0.5, "원활"), (5000, 0.5, "보통"))
# bh month, training month, development test month, reserved confirmation months (YR-332-ca step 3)
USED = (9400777, 12104101, 12204201, 12304301, 12404401, 12504501)
BX_OUT, BX_ROOT = Path("outputs/reports/yr332_gate_age_curve/flat"), CACHE / "gate-age" / "flat"
QUIET_ROOT = CACHE / "quiet-month" / "flat"
CHECKPOINTS = {"bx_flat": BX_ROOT / "models" / "update-3.pt", "quiet_flat": QUIET_ROOT / "models" / "update-3.pt"}
MODEL_SHA = {"bx_flat": "f1c44bad72063264"}
CHECK_FIELDS = ("sampling_seed", "checkpoint_sha256", "decisions", "nontrivial", "anchors", "decisions_sha256",
                "month", "gate_age_arm", "wait_promotion")
PYTHON = [sys.executable, "-X", "utf8", "-u"]


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf8", newline="\n")
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def note(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


def found_anywhere(values):
    from confirmation_months import MAX_BYTES, NUMBER, ROOTS, SUFFIXES
    own = {Path(__file__).resolve(), OUT.resolve()}
    paths = [p for root in ROOTS for p in Path(root).rglob("*") if p.suffix in SUFFIXES and p.is_file()]
    paths += [p for p in Path(".").glob("*.md") if p.is_file()]
    for p in paths:
        r = p.resolve()
        if r in own or OUT.resolve() in r.parents:
            continue
        data = p.read_bytes()
        if len(data) > 0 and {int(m) for m in NUMBER.findall(data)} & values:
            return p.as_posix()
    return None


def inputs():
    from confirmation_months import day_seeds
    from month_crane_input import build
    from yard_rl.v7.stage.month import plan_month
    from yard_rl.v7.stage.seed_bundle import file_sha256
    taken = {s for seed in USED for s in (seed, *day_seeds(seed))}
    for split, candidates in CANDIDATES.items():
        if INFO[split].exists():
            info = read(INFO[split])
            if file_sha256(CACHE / info["path"]) != info["sha256"]:
                raise ValueError(f"Stored quiet {split} month changed")
            taken |= {info["seed"], *day_seeds(info["seed"])}
            note(f"{split} month kept: seed {info['seed']}")
            continue
        skipped = {}
        for seed in candidates:
            mine = {seed, *day_seeds(seed)}
            where = "an earlier month" if mine & taken else found_anywhere(mine)
            if where is None:
                break
            skipped[seed] = where
        else:
            raise ValueError(f"No free {split} seed: {skipped}")
        taken |= mine
        days = plan_month(seed, weights=QUIET_WEIGHTS)
        target = CACHE / f"quiet-{split}.json.gz"
        with TemporaryDirectory(dir=CACHE, prefix=f"quiet-{split}-") as scratch:
            a, b = (Path(scratch) / name / target.name for name in ("first", "second"))
            first, second = build(seed, days, a), build(seed, days, b)
            if first != second or (target.exists() and file_sha256(target) != first["sha256"]):
                raise ValueError("Independent month generation disagrees")
            if not target.exists():
                a.replace(target)
        loads = [d.load for d in days]
        save(INFO[split], dict(split=f"quiet-{split}", seed=seed, skipped_candidates=skipped,
                               weights=[list(w) for w in QUIET_WEIGHTS], days=[d.as_dict() for d in days],
                               orders=sum(loads), loads={str(v): loads.count(v) for v in sorted(set(loads))},
                               independent_builds=2, **first))
        note(f"{split} month built: seed {seed}, {sum(loads)} orders, {first['sha256'][:12]}")


def content_sha256(path):
    """sha256 of a gzip file's content: gzip writes the write time into its header, so file hashes differ per run."""
    digest = hashlib.sha256()
    with gzip.open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check():
    """bx condition 2's first rollout replayed with this code: every recorded field and the decisions themselves.

    2026-11-30: the first try compared the stored gzip file hashes, which carry the write time; it stopped the
    campaign although all decisions were identical. The decisions are compared after decompression; an existing
    replay is compared again instead of replayed.
    """
    import torch
    import short_window_train as swt
    from yard_rl.v7.stage.seed_bundle import file_sha256
    torch.set_num_threads(1)   # as the registered rollout processes
    swt.configure_gate_age("flat")
    swt.ROOT, swt.OUT = CACHE / "quiet-month" / "check", OUT / "check"
    replay, replayed = OUT / "check" / "runs" / "wave-0-0.json", CACHE / "quiet-month" / "check" / "wave-0-0" / "decisions.json.gz"
    if replay.exists() and replayed.exists() and file_sha256(replayed) == read(replay)["decisions_sha256"]:
        record = read(replay)
    else:
        record = swt.rollout("wave-0-0", swt.START, swt.seed_of(0, 0), 82880)
    old = read(BX_OUT / "runs" / "wave-0-0.json")
    stored = BX_ROOT / "wave-0-0" / "decisions.json.gz"
    if file_sha256(stored) != old["decisions_sha256"]:
        raise ValueError("bx condition 2's stored decisions changed")
    same = {k: record.get(k) == old.get(k) for k in CHECK_FIELDS if k != "decisions_sha256"}
    contents = dict(replayed=content_sha256(replayed), stored=content_sha256(stored))
    same["decisions_content"] = contents["replayed"] == contents["stored"]
    save(OUT / "check" / "equivalence.json", dict(
        purpose="bx condition 2's first rollout replayed with this commit's code; every field and the decisions must match",
        method="recorded fields, and the decisions compared after decompression (gzip headers carry the write time)",
        passed=all(same.values()), fields=same, decisions_content_sha256=contents,
        gzip_file_sha256=dict(replayed=record["decisions_sha256"], stored=old["decisions_sha256"]),
        replayed=record, stored=old, commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()))
    if not all(same.values()):
        raise ValueError(f"This code does not reproduce bx condition 2: {same}")
    note("check passed: bx condition 2's first rollout reproduced")


def evaluate(name):
    import torch
    import month_crane_replay
    from yard_rl.v7.crane.no_wait_promotion import NoWaitPromotionResolver
    from yard_rl.v7.stage.month import DAY_S
    from yard_rl.v7.stage.seed_bundle import file_sha256
    torch.set_num_threads(1)
    folder = OUT / "quiet-test" / name
    if (folder / "result.json").exists():
        return
    if name == "rule":
        month_crane_replay.run("SPT_UNGUARDED", False, info_path=INFO["test"], manifest_dir=CACHE, folder=folder)
    else:
        checkpoint = CHECKPOINTS[name]
        if name in MODEL_SHA and not file_sha256(checkpoint).startswith(MODEL_SHA[name]):
            raise ValueError(f"Unexpected {name} model")
        month_crane_replay.run("trained", False, info_path=INFO["test"], manifest_dir=CACHE, checkpoint=checkpoint,
                               folder=folder, horizon=30 * DAY_S, resolver_factory=NoWaitPromotionResolver)
    result = read(folder / "result.json")
    result.update(arm_name=name, wait_promotion=False, checkpoint_sha256=None if name == "rule" else file_sha256(checkpoint))
    save(folder / "result.json", result)
    note(f"{name} evaluated on the quiet test month")


def campaign():
    subprocess.run([*PYTHON, "scripts/v7/short_window_train.py", "train-campaign", "--gate-age", "flat", "--quiet-month",
                    "--train-device", "cuda", "--inference-device", "cpu"], check=True, env={**os.environ, "PYTHONPATH": "src"})


def kill_tree(proc):
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)


def run_all():
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        raise RuntimeError("Commit the code before a registered run")
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": "src"}
    side = {name: subprocess.Popen([*PYTHON, __file__, *args], env=env, stderr=subprocess.STDOUT,
                                   stdout=(logs / f"{name}.log").open("w", encoding="utf8"))
            for name, args in (("check", ["check"]), ("rule", ["evaluate", "rule"]), ("bx_flat", ["evaluate", "bx_flat"]))}
    main = subprocess.Popen([*PYTHON, __file__, "campaign"], env=env)
    note("check, two baselines and the campaign started")
    while main.poll() is None:
        if side["check"].poll() not in (None, 0):
            kill_tree(main)
            raise RuntimeError("The equivalence check failed; the campaign was stopped")
        time.sleep(30)
    if main.returncode:
        raise RuntimeError("The campaign failed")
    evaluate("quiet_flat")
    failed = [name for name, proc in side.items() if proc.wait() != 0]
    if failed:
        raise RuntimeError(f"Failed: {failed}; logs under {logs}")
    save(OUT / "run-complete.json", dict(finished=time.strftime("%Y-%m-%d %H:%M:%S %z"),
                                         commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()))
    note("all complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inputs", "check", "evaluate", "campaign", "all"))
    parser.add_argument("name", nargs="?", choices=("rule", "bx_flat", "quiet_flat"))
    args = parser.parse_args()
    if args.action == "evaluate":
        evaluate(args.name)
    else:
        {"inputs": inputs, "check": check, "campaign": campaign, "all": run_all}[args.action]()
