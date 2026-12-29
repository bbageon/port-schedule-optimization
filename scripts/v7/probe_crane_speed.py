"""Does slower crane work explain the missing queues in the cargo-flow environments? (YR-332-ed sensitivity)

    run <factor> <rule> <name>     one replay with every crane time multiplied by `factor` (existing outputs are untouched)
    report                         truck times, time at the block by hourly orders, and SPT against FCFS per factor
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import sys

sys.path[:0] = ['src', 'scripts/v7']
import check_cargo_flow_environments as C  # noqa: E402

BASE = C.ROOT
OUT = C.OUT / 'crane-speed.json'


def run(factor, rule, name):
    import torch
    torch.set_num_threads(1)
    import month_crane_replay as replay
    from icrl_environments import RULES, save
    build = replay.build_h21_profile

    def slower():
        p = build()
        return dataclasses.replace(p, cranes=tuple(dataclasses.replace(c, **{
            f.name: getattr(c, f.name) / factor if f.name.endswith('_mps') else getattr(c, f.name) * factor
            for f in dataclasses.fields(c) if f.name.endswith(('_mps', '_time_s'))}) for c in p.cranes))

    replay.build_h21_profile = slower
    folder = BASE / f'crane-x{factor:g}' / rule / name
    result = replay.run(RULES[rule], False, info_path=C.INPUTS / name / 'input.json', manifest_dir=C.INPUTS / name, folder=folder)
    save(folder / 'done.json', dict(factor=factor, complete=bool(result['complete'])))


def report():
    out = {}
    for base in [BASE, *sorted(BASE.glob('crane-x*'))]:
        C.ROOT = base
        names = sorted({p.parent.name for p in (BASE / 'crane-x2' / 'spt').glob('*/done.json')})
        rows = {(r, n): C.outcome_row((r, n)) for r in ('fcfs', 'spt') for n in names if (base / r / n / 'done.json').exists()}
        both = [n for n in names if ('fcfs', n) in rows and ('spt', n) in rows]
        change = lambda k: [round(100 * (rows['spt', n][k] / rows['fcfs', n][k] - 1), 2) for n in both]
        flat = lambda rule, k: [v for n in both for v in rows[rule, n][k]]
        out['x1' if base == BASE else base.name[6:]] = dict(environments=both, spt_truck_time_percent=change('truck_hours'), spt_quay_time_percent=change('ship_hours'),
            quay_time_over_plan=C.times(flat('fcfs', 'quay_over_plan')), service=C.times(flat('fcfs', 'service')),
            **{rule: C.times(flat(rule, 'total')) | dict(at_block_by_hourly_orders=C.load_curve(flat(rule, 'near'))) for rule in ('fcfs', 'spt')})
    OUT.write_text(json.dumps(dict(schema='crane-speed-sensitivity-v1', **out), indent=1) + '\n', encoding='utf-8', newline='\n')
    for k, v in out.items():
        print(k, json.dumps(v))


if __name__ == '__main__':
    report() if sys.argv[1] == 'report' else run(float(sys.argv[2]), *sys.argv[3:])
