"""YR-332-ca step 2: check the connecting-day exclusion for training anchors on real decision times.

The saved last-wave anchors of six trainings (82,880 decisions a month each) are the before value: the share drawn
from day 0, day 29 and the drain after day 30. Their decision times then stand in for a month's sample list:
with the option off `draw_anchors` must return exactly the trainers' current expression; with it on every anchor
lies in [1 day, 29 days), none repeats, and the count is min(keep, eligible).

  python scripts/v7/check_train_day_anchors.py     writes outputs/reports/yr332_month_data_audit/connection-days/summary.json
"""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import torch

from yard_rl.v7.crane.train_anchors import ANCHOR_SEED_OFFSET, draw_anchors
from yard_rl.v7.stage.month import DAY_S, train_window_s

REPO = Path(__file__).resolve().parents[2]
BUILD = REPO / "build/yr332_joint_turnaround"
OUT = REPO / "outputs/reports/yr332_month_data_audit/connection-days"
WAVES = {"bp": "short-window", "bt_eta": "planned-times/eta", "bt_etw": "planned-times/etw",
         "bt_both": "planned-times/both", "bt_both_need": "planned-times/both_need", "bx_flat": "gate-age/flat"}
SEEDS = (0, 10017, 10033, 123456)
KEEPS = (1000, 50000, 75000, 82880)


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def times_of(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        return [a["global_observation"]["decision_time"] for a in json.load(stream)["anchors"]]


def shares(times):
    n = len(times)
    first = sum(t < DAY_S for t in times)
    last = sum(29 * DAY_S <= t < 30 * DAY_S for t in times)
    drain = sum(t >= 30 * DAY_S for t in times)
    return dict(decisions=n, day0=first / n, day29=last / n, drain=drain / n, outside=(first + last + drain) / n)


def main():
    lo, hi = train_window_s(30)
    rows, checks = {}, 0
    for name, folder in WAVES.items():
        path = BUILD / folder / "wave-3-0" / "decisions.json.gz"
        times = times_of(path)
        samples = [SimpleNamespace(global_observation=dict(decision_time=t)) for t in times]
        eligible = sum(lo <= t < hi for t in times)
        for seed in SEEDS:
            for keep in KEEPS:
                old = torch.randperm(len(samples), generator=torch.Generator().manual_seed(seed + ANCHOR_SEED_OFFSET))[:keep].tolist()
                if draw_anchors(samples, keep, seed) != old:
                    raise ValueError("The default path changed the trainers' anchors")
                new = draw_anchors(samples, keep, seed, train_days_only=True)
                if len(new) != min(keep, eligible) or len(set(new)) != len(new):
                    raise ValueError("Wrong number of anchors or a repeated anchor")
                if any(not lo <= times[i] < hi for i in new):
                    raise ValueError("An anchor lies outside the learning days")
                checks += 1
        after = draw_anchors(samples, 50000, 0, train_days_only=True)
        rows[name] = dict(source=path.relative_to(REPO).as_posix(), sha256=file_sha256(path), before=shares(times),
                          after_keep_50000=shares([times[i] for i in after]), eligible=eligible)
    code = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                                capture_output=True, text=True).stdout.strip())
    summary = dict(task="YR-332-ca step 2", code=code, tracked_files_dirty=dirty, window_s=[lo, hi],
                   seeds=list(SEEDS), keeps=list(KEEPS), checks_passed=checks, waves=rows,
                   script_sha256=file_sha256(Path(__file__)),
                   helper_sha256=file_sha256(REPO / "src/yard_rl/v7/crane/train_anchors.py"))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "summary.json"
    path.write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n", encoding="utf8", newline="\n")
    print(path.relative_to(REPO).as_posix(), file_sha256(path), checks, "checks")
    for name, r in rows.items():
        print(name, f'before {r["before"]["outside"]:.2%}', f'after {r["after_keep_50000"]["outside"]:.2%}',
              "eligible", r["eligible"], "of", r["before"]["decisions"])


if __name__ == "__main__":
    main()
