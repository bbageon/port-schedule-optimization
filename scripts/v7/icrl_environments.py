"""Build and check the synthetic environments for in-context RL (YR-332-ec).

    build [--splits train validation test test_out] [--workers N]   sealed inputs, resumable
    replay <name> [--rule R]                                         one rule replay (default SPT, no promotion)
    replays <name> ... [--rule R] [--workers N]                      several rule replays in parallel

Inputs go to build/yr332_icrl/environments/<name>/, replays to build/yr332_icrl/<rule>/<name>/ (both untracked).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path[:0] = ['src', 'scripts/v7']
from yard_rl.v7.stage import environments as E  # noqa: E402

CAL = Path('outputs/reports/yr332_confirmed_demand')
ROOT = Path('build/yr332_icrl')
INPUTS = ROOT / 'environments'
RULES = {'spt': 'SPT_UNGUARDED', 'fcfs': 'FCFS_ARRIVAL'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=1) + '\n', encoding='utf-8')
    tmp.replace(path)


def calibration():
    minute = read(CAL / 'confirmed/multiscale-minute-calibration.json')['parameters']
    return read(CAL / 'bank.json'), dict(method='correlated_minutes', parameters=minute), read(CAL / 'confirmed/visit-link.json')


def build_one(split, index):
    from yard_rl.v7.stage.seed_bundle import save_seed_bundle
    bank, within, links = calibration()
    env = E.sample_environment(split, index, bank)
    folder = INPUTS / env.name
    if (folder / 'input.json').exists():
        return env.name, 'kept'
    document, report = E.build_environment(env, bank, within_hour=within, visit_link=links)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / 'month.json.gz'
    target.unlink(missing_ok=True)          # a bundle without input.json is an interrupted build
    info = save_seed_bundle(document, target)
    save(folder / 'input.json', dict(seed=env.seed, **report, **info))
    return env.name, 'built'


def build(splits, workers):
    jobs = [(s, i) for s in splits for i in range(E.SPLITS[s][1])]
    failed = []
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(build_one, *j): j for j in jobs}
        for f in as_completed(futures):
            try:
                print(*f.result(), flush=True)
            except Exception as error:                       # reported and counted, never replaced silently
                failed.append((futures[f], repr(error)))
                print('FAILED', futures[f], repr(error), flush=True)
    print(f'{len(jobs) - len(failed)}/{len(jobs)} environments ready', flush=True)
    return failed


def replay(name, rule):
    import torch
    torch.set_num_threads(1)
    import month_crane_replay
    folder = ROOT / rule / name
    result = month_crane_replay.run(RULES[rule], False, info_path=INPUTS / name / 'input.json',
                                    manifest_dir=INPUTS / name, folder=folder)
    save(folder / 'done.json', dict(name=name, rule=RULES[rule], complete=bool(result['complete'])))


def replays(names, rule, workers):
    base = ROOT / rule
    waiting = [n for n in names if not (base / n / 'done.json').exists()]
    running, failed = {}, []
    while waiting or running:
        while waiting and len(running) < workers:
            n = waiting.pop(0)
            (base / n).mkdir(parents=True, exist_ok=True)
            log = (base / n / 'log.txt').open('w', encoding='utf-8')
            running[n] = subprocess.Popen([sys.executable, '-X', 'utf8', __file__, 'replay', n, '--rule', rule], stdout=log,
                                          stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                          env=os.environ | {'OMP_NUM_THREADS': '1'}), log, time.time()
        time.sleep(2)
        for n, (p, log, t) in list(running.items()):
            if p.poll() is not None:
                log.close()
                del running[n]
                failed += [n] * bool(p.returncode)
                print(n, 'exit', p.returncode, round(time.time() - t), 's', flush=True)
    return failed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('build')
    p.add_argument('--splits', nargs='+', default=list(E.SPLITS), choices=list(E.SPLITS))
    p.add_argument('--workers', type=int, default=12)
    p = sub.add_parser('replay')
    p.add_argument('name')
    p.add_argument('--rule', default='spt', choices=list(RULES))
    p = sub.add_parser('replays')
    p.add_argument('names', nargs='+')
    p.add_argument('--rule', default='spt', choices=list(RULES))
    p.add_argument('--workers', type=int, default=16)
    a = parser.parse_args()
    if a.command == 'build':
        sys.exit(bool(build(a.splits, a.workers)))
    elif a.command == 'replay':
        replay(a.name, a.rule)
    else:
        sys.exit(bool(replays(a.names, a.rule, a.workers)))
