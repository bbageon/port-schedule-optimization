"""Check the synthetic environments against 13 measured days (YR-332-ec). Reads stored inputs and SPT replays only.

    python scripts/v7/check_icrl_environments.py inputs     realised input statistics and the history-information test (G1)
    python scripts/v7/check_icrl_environments.py outcomes   truck times under SPT and first-come-first-served (G0)

G0 (YR-332-dz draft): median 11.7-20.4 min, 90th percentile at most 60 min, over 240 min at most 1 %.
G1 (YR-332-eb): the 3-day block history lowers the volume prediction error by at least 5 %.
"""
from __future__ import annotations

import collections
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import statistics as st
import sys

sys.path[:0] = ['src', 'scripts/v7']
from compare_synthetic_fidelity import block_dispersion, load, quantiles, share, tv  # noqa: E402

ROOT = Path('build/yr332_icrl')
INPUTS = ROOT / 'environments'
OUT = Path('outputs/reports/yr332_icrl_environments')
MEASURED = Path('outputs/reports/yr332_synthetic_fidelity/summary.json')
HISTORY = Path('outputs/reports/yr332_in_context_design/context-information.json')


def document(name):
    return json.load(gzip.open(INPUTS / name / 'month.json.gz', 'rt', encoding='utf-8'))


def input_row(name):
    import numpy as np
    s, info = document(name)['schedule'], load(INPUTS / name / 'input.json')
    blocks = [f'Y{i + 1:02d}' for i in range(21)]
    n = len(info['days'])
    x = np.zeros((21, n * 24))
    for e in s:
        x[blocks.index(e['block']), int(e['arrival_s'] // 3600)] += 1
    day = x.reshape(21, n, 24).sum(2)
    rel = day / day.mean(0)
    visits, linked = {e['visit']['id'] for e in s if e.get('visit')}, sum(bool(e.get('visit')) for e in s)
    return dict(name=name, orders=len(s), hours=x.sum(0).reshape(n, 24).sum(0).tolist(), hourly=x.tolist(),
                busiest_over_mean=float(np.median(rel.max(0))), cv=float(np.median(rel.std(0))),
                next_day_correlation=float(np.median([np.corrcoef(rel[:, i], rel[:, i + 1])[0, 1] for i in range(n - 1)])),
                pickup_share=sum(e['flow'] == 'GATE_OUT' for e in s) / len(s),
                multi_container_visits=len(visits) / (len(s) - linked + len(visits)),
                block_dispersion_10min=block_dispersion([(e['arrival_s'], e['block']) for e in s]),
                peak_block_hour=float(x.max()), planned_waiting_exits=info['planned_waiting_exits'],
                planned_fill=info['planned_fill'], days=n)


def history_information(rows):
    """Same target, inputs and linear fit as `probe_context_information.score`, fitted on half of the environments."""
    import numpy as np
    from probe_context_information import AHEAD, PAST
    table = []
    for i, r in enumerate(rows):
        x = np.array(r['hourly'])
        usual = x.reshape(21, -1, 24).mean((0, 1))
        for t in range(PAST * 24, x.shape[1] - AHEAD + 1, 2):
            season = sum(usual[(t + k) % 24] for k in range(AHEAD))
            for b in range(21):
                same = np.mean([x[b, t - 24 * k:t - 24 * k + AHEAD].sum() for k in range(1, PAST + 1)])
                table.append((i % 2, x[b, t:t + AHEAD].sum(), season, x[b, t - 1], x[b, t - 3:t].sum(), same, x[b, t - 72:t].sum()))
    r = np.array(table)
    fit, test, out = r[:, 0] == 0, r[:, 0] == 1, {}
    for name, cols in (('present', [2, 3, 4]), ('present_and_history', [2, 3, 4, 5, 6])):
        a = np.c_[np.ones(len(r)), r[:, cols]]
        w = np.linalg.lstsq(a[fit], r[fit, 1], rcond=None)[0]
        e = r[test, 1] - a[test] @ w
        out[name] = dict(r2=round(1 - (e @ e) / ((r[test, 1] - r[test, 1].mean()) ** 2).sum(), 3),
                         mean_absolute_error=round(float(np.abs(e).mean()), 2))
    out['error_reduction'] = round(1 - out['present_and_history']['mean_absolute_error'] / out['present']['mean_absolute_error'], 3)
    return out


def inputs():
    names = sorted(p.parent.name for p in INPUTS.glob('*/input.json'))
    with ProcessPoolExecutor(12) as pool:
        rows = list(pool.map(input_row, names))
    real, out = load(MEASURED)['real'], {}
    keys = ('orders', 'busiest_over_mean', 'cv', 'next_day_correlation', 'pickup_share', 'multi_container_visits',
            'block_dispersion_10min', 'peak_block_hour')
    for split in sorted({r['name'].rsplit('-', 1)[0] for r in rows}):
        part = [r for r in rows if r['name'].rsplit('-', 1)[0] == split]
        out[split] = dict(environments=len(part), planned_waiting_exits=sum(r['planned_waiting_exits'] for r in part),
            curve_gap_to_measured=round(tv(share([sum(h) for h in zip(*(r['hours'] for r in part))]), real['hour_share']), 4),
            planned_fill=dict(mean=round(st.mean(r['planned_fill']['mean'] for r in part), 3),
                              minimum=round(min(r['planned_fill']['minimum'] for r in part), 3),
                              maximum=round(max(r['planned_fill']['maximum'] for r in part), 3)),
            **{k: dict(minimum=round(min(r[k] for r in part), 3), median=round(st.median(r[k] for r in part), 3),
                       maximum=round(max(r[k] for r in part), 3)) for k in keys})
        if len(part) >= 8:
            out[split]['history_information'] = history_information(part)
    result = dict(schema='icrl-environment-inputs-v1', measured=dict(
        busiest_over_mean=real['concentration']['busiest_over_mean'], cv=real['concentration']['cv'],
        next_day_correlation=real['concentration']['next_day_correlation'], pickup_share=real['pickup_share'],
        multi_container_visits=real['multi_container_visits'], block_dispersion_10min=real['block_dispersion_10min'],
        day_to_day_curve_gap=real['day_to_day_curve_gap'], history_information=load(HISTORY)['measured']), splits=out)
    return 'inputs.json', result


def outcome_row(rule, name):
    folder = ROOT / rule / name
    n, conf = len(load(INPUTS / name / 'input.json')['days']), load(INPUTS / name / 'input.json')['environment']
    doc = document(name)
    streams = {(int(d), r['block']): r['work'].lower() for d, rows in doc['vessels_by_day'].items() for r in rows}
    entry = {e['job_id']: e for e in doc['schedule']}
    rows, near = [], collections.defaultdict(list)
    with gzip.open(folder / 'trucks.jsonl.gz', 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if 1 <= r['day']:                       # the first day only connects the starting yard
                m = r['seconds'] / 60
                rows.append(m)
                near[streams.get((r['day'], entry[r['job']]['block']), 'no_quay_work')].append(m)
    ships = load(folder / 'ships.json')
    return dict(name=name, minutes=rows, near=dict(near), days=n, cv=conf['cv'], weekday_orders=conf['weekday_orders'],
                peak=conf['peak_utilization'], ship_hours=[s['seconds'] / 3600 for s in ships],
                unfinished=sum(s['finish'] is None for s in ships), complete=load(folder / 'done.json')['complete'])


def summary(m):
    return quantiles(m) | dict(over_240min_share=round(sum(v > 240 for v in m) / len(m), 4))


def rule_outcome(rule, names):
    with ProcessPoolExecutor(12) as pool:
        rows = list(pool.map(outcome_row, [rule] * len(names), names))
    every = [m for r in rows for m in r['minutes']]
    total = summary(every)
    near = {k: summary([m for r in rows for m in r['near'].get(k, [])]) for k in ('load', 'discharge', 'no_quay_work')}
    passed = dict(median=11.7 <= total['p50'] <= 20.4, p90=total['p90'] <= 60, over_240min=total['over_240min_share'] <= .01)
    return dict(all_complete=all(r['complete'] for r in rows), trucks_min=total, by_quay_work_in_block_that_day=near,
        ship_hours=quantiles([h for r in rows for h in r['ship_hours']]), G0=passed | dict(passed=all(passed.values())),
        by_environment={r['name']: dict(cv=round(r['cv'], 2), weekday_orders=round(r['weekday_orders']), peak=round(r['peak'], 2),
                                        **{k: v for k, v in summary(r['minutes']).items() if k in ('p50', 'p90', 'mean', 'over_240min_share')}) for r in rows})


def outcomes():
    done = [{p.parent.name for p in (ROOT / rule).glob('*/done.json')} for rule in ('spt', 'fcfs')]
    names = sorted(done[0] & done[1])
    real = load(MEASURED)['real']
    return 'outcomes.json', dict(schema='icrl-environment-outcomes-v1', environments=len(names),
        measured=real['entry_to_done_min']['all'] | dict(over_240min_share=real['entry_to_done_over_240min_share']),
        rules={rule: rule_outcome(rule, names) for rule in ('spt', 'fcfs')})


if __name__ == '__main__':
    file, value = dict(inputs=inputs, outcomes=outcomes)[sys.argv[1]]()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / file).write_text(json.dumps(value, ensure_ascii=False, indent=1) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(value, ensure_ascii=False, indent=1))
