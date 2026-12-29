"""Build and replay the random cargo-flow environments (YR-332-ed).

    build <split> [--indices 0 1 ...] [--workers N]         sealed inputs, resumable
    replay <name> [--rule fcfs|spt]                          one rule replay
    replays [names ...] [--rules fcfs spt] [--workers N]     several rule replays in parallel (default: all validation)

Inputs go to build/yr332_cargo_flow/environments/<name>/, replays to build/yr332_cargo_flow/<rule>/<name>/ (untracked).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path[:0] = ['src', 'scripts/v7']
from icrl_environments import CAL, RULES, read, save  # noqa: E402
from yard_rl.v7.stage import cargo_flow as F  # noqa: E402

ROOT = Path('build/yr332_cargo_flow')
INPUTS = ROOT / 'environments'
VISITS = Path('outputs/reports/yr332_random_generator/crane-visit-link.json')


def build_one(split, index):
    from yard_rl.v7.stage.seed_bundle import save_seed_bundle
    folder = INPUTS / f'{split}-{index:04d}'
    if (folder / 'input.json').exists():
        return folder.name, 'kept'
    started = time.time()
    env = F.sample_environment(split, index, read(CAL / 'bank.json'))
    within = dict(method='correlated_minutes', parameters=read(CAL / 'confirmed/multiscale-minute-calibration.json')['parameters'])
    document, report = F.build_document(env, within_hour=within, visit_link=read(VISITS))
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / 'month.json.gz'
    target.unlink(missing_ok=True)                 # a bundle without input.json is an interrupted build
    info = save_seed_bundle(document, target)
    save(folder / 'input.json', dict(seed=env['seed'], **report, **info))
    return folder.name, f'built {time.time() - started:.0f}s'


def build(split, indices, workers):
    failed = []
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(build_one, split, i): i for i in indices}
        for f in as_completed(futures):
            try:
                print(*f.result(), flush=True)
            except Exception as error:             # reported and counted, never replaced silently
                failed.append(futures[f])
                print('FAILED', split, futures[f], repr(error)[:600], flush=True)
    print(f'{len(indices) - len(failed)}/{len(indices)} environments ready', flush=True)
    return failed


def replay(name, rule):
    import torch
    torch.set_num_threads(1)
    import month_crane_replay
    folder = ROOT / rule / name
    result = month_crane_replay.run(RULES[rule], False, info_path=INPUTS / name / 'input.json',
                                    manifest_dir=INPUTS / name, folder=folder)
    save(folder / 'done.json', dict(name=name, rule=RULES[rule], complete=bool(result['complete'])))


def replays(names, rules, workers):
    waiting = [(r, n) for n in names for r in rules if not (ROOT / r / n / 'done.json').exists()]
    running, failed = {}, []
    while waiting or running:
        while waiting and len(running) < workers:
            rule, name = waiting.pop(0)
            folder = ROOT / rule / name
            folder.mkdir(parents=True, exist_ok=True)
            log = (folder / 'log.txt').open('w', encoding='utf-8')
            running[rule, name] = subprocess.Popen(
                [sys.executable, '-X', 'utf8', __file__, 'replay', name, '--rule', rule], stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, env=os.environ | {'OMP_NUM_THREADS': '1'}), log, time.time()
        time.sleep(1)
        for key, (p, log, t) in list(running.items()):
            if p.poll() is not None:
                log.close()
                del running[key]
                failed += [key] * bool(p.returncode)
                print(*key, 'exit', p.returncode, round(time.time() - t), 's', flush=True)
    return failed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('build')
    p.add_argument('split', choices=list(F.SPLITS))
    p.add_argument('--indices', nargs='+', type=int)
    p.add_argument('--workers', type=int, default=12)
    p = sub.add_parser('replay')
    p.add_argument('name')
    p.add_argument('--rule', default='fcfs', choices=list(RULES))
    p = sub.add_parser('replays')
    p.add_argument('names', nargs='*')
    p.add_argument('--rules', nargs='+', default=['fcfs', 'spt'], choices=list(RULES))
    p.add_argument('--workers', type=int, default=16)
    a = parser.parse_args()
    if a.command == 'build':
        sys.exit(bool(build(a.split, a.indices or list(range(F.SPLITS[a.split][1])), a.workers)))
    elif a.command == 'replay':
        replay(a.name, a.rule)
    else:
        names = a.names or [f'validation-{i:04d}' for i in range(F.SPLITS['validation'][1])]
        sys.exit(bool(replays(names, a.rules, a.workers)))
