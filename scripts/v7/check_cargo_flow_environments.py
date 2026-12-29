"""Check the random cargo-flow environments against measured crane blocks (YR-332-ed). Thresholds are design section 6.

    inputs     conservation and time order from the saved files, input statistics, G1 (history helps on measured days)
    prior      prior predictive check on 300 plans of the training split (plans only, nothing is replayed)
    outcomes   truck times under first-come-first-served (G0) and SPT, split into travel and time at the block
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import datetime as dt
import glob
import gzip
import json
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = ['src', 'scripts/v7']
from cargo_flow_environments import INPUTS, ROOT  # noqa: E402
from yard_rl.v7.reward.joint_turnaround import VESSEL_TIME_WEIGHT  # noqa: E402

REPORT = Path('outputs/reports/yr332_random_generator')
OUT = REPORT / 'validation'
BLOCKS = [f'Y{i + 1:02d}' for i in range(21)]
G0 = dict(median=(15., 28.), p90=69., over_240min_share=.01)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def document(name):
    return json.load(gzip.open(INPUTS / name / 'month.json.gz', 'rt', encoding='utf-8'))


def spread(x, digits=3):
    return dict(minimum=round(float(np.min(x)), digits), median=round(float(np.median(x)), digits), maximum=round(float(np.max(x)), digits))


def skew(day):
    """Blocks x days -> the statistics measured in `measure_crane_block_orders.shape`."""
    s = day / day.sum(0) * len(day)
    return dict(orders_per_day=float(day.sum(0).mean()), block_cv=float(s.std(0).mean()), busiest_over_mean=float(s.max(0).mean()),
                next_day_correlation=float(np.mean([np.corrcoef(s[:, i], s[:, i + 1])[0, 1] for i in range(day.shape[1] - 1)])))


def conservation(doc):
    """Rebuilt from the saved rows only: where every box comes from, when it leaves, and the stock in between."""
    enter = {row['container_id']: (0., b) for b, rows in doc['initial_inventory'].items() for row in rows}
    leave, twice = {}, 0
    for e in doc['schedule']:
        at = e['arrival_s'] + e['travel_s']
        if e['flow'] == 'GATE_IN':
            twice += e['con_no'] in enter
            enter[e['con_no']] = at, e['block']
        else:
            twice += e['target'] in leave
            leave[e['target']] = at, e['block']
    for r in (r for rows in doc['vessels_by_day'].values() for r in rows):
        for m in range(r['moves']):
            at = r['start_s'] + m * r['cadence_s']
            if r['work'] == 'DISCHARGE':
                name = f"IN_{r['block']}:J-{r['key']}-{m:04d}"
                twice += name in enter
                enter[name] = at, r['block']
            else:
                twice += r['targets'][m] in leave
                leave[r['targets'][m]] = at, r['block']
    events = defaultdict(list)
    for sign, table in ((1, enter), (-1, leave)):
        for at, b in table.values():
            events[b].append((at, sign))
    low, high = 0, 0
    for rows in events.values():
        stock = np.cumsum([s for _, s in sorted(rows, key=lambda x: (x[0], -x[1]))])
        low, high = min(low, int(stock.min())), max(high, int(stock.max()))
    return dict(boxes=len(enter), exits=len(leave), named_twice=twice, exit_without_entry=len(set(leave) - set(enter)),
                exit_before_entry=sum(leave[c][0] <= enter[c][0] for c in leave if c in enter),
                exit_from_other_block=sum(leave[c][1] != enter[c][1] for c in leave if c in enter),
                lowest_stock=low, highest_stock_share=round(high / 1440, 3))


def input_row(name):
    from compare_synthetic_fidelity import block_dispersion
    doc, info = document(name), load(INPUTS / name / 'input.json')
    s, days = doc['schedule'], len(doc['days'])
    x = np.zeros((21, days * 24))
    for e in s:
        x[BLOCKS.index(e['block']), int(e['arrival_s'] // 3600)] += 1
    calls = defaultdict(lambda: defaultdict(Counter))
    for r in (r for rows in doc['vessels_by_day'].values() for r in rows):
        calls[r['ship']][r['work']][r['block']] += r['moves']
    big = {w: [c[w] for c in calls.values() if sum(c[w].values()) >= 100] for w in ('DISCHARGE', 'LOAD')}
    visits, linked = {e['visit']['id'] for e in s if e.get('visit')}, sum(bool(e.get('visit')) for e in s)
    return dict(name=name, hourly=x.tolist(), first_weekday=info['environment']['conditions']['first_weekday'], conservation=conservation(doc),
                **skew(x.reshape(21, days, 24).sum(2)), pickup_share=sum(e['flow'] == 'GATE_OUT' for e in s) / len(s),
                quay_moves_per_day=info['quay_moves'] / days, multi_container_visits=len(visits) / (len(s) - linked + len(visits)),
                clustering_10min=block_dispersion([(e['arrival_s'], e['block']) for e in s]),
                peak_crane_load=info['peak_crane_load'], mean_fill=info['planned_fill']['mean'], highest_fill=info['planned_fill']['maximum'],
                blocks_per_call=[sum(v >= .02 * sum(c.values()) for v in c.values()) for w in big for c in big[w]],
                busiest_block_of_call=[max(c.values()) / sum(c.values()) for w in big for c in big[w]],
                rejected=info['environment']['rejected'])


def inputs(pool):
    from measure_crane_block_orders import crane_hours
    from prior_predictive_cargo_flow import across_environments, features
    rows = list(pool.map(input_row, sorted(p.parent.name for p in INPUTS.glob('validation-*/input.json'))))
    crane, cargo, links = load(REPORT / 'crane-block-orders.json'), load(REPORT / 'cargo-flow.json'), load(REPORT / 'crane-visit-link.json')
    measured = dict(orders_per_day=crane['orders_per_day'], block_cv=crane['crane_blocks']['cv_per_day'],
        busiest_over_mean=crane['crane_blocks']['busiest_over_mean'], next_day_correlation=crane['crane_blocks']['next_day_correlation'],
        pickup_share=crane['pickup_share'], multi_container_visits=links['source']['multi_container_visits'],
        clustering_10min=crane['arrival_detail']['crane_blocks']['clustering_10min'],
        quay_moves_per_day=round(cargo['calls']['per_day']['mean'] * (cargo['calls']['discharge']['mean'] + cargo['calls']['load']['mean'])))
    broken = {k: sum(r['conservation'][k] for r in rows) for k in ('named_twice', 'exit_without_entry', 'exit_before_entry', 'exit_from_other_block')}
    broken['negative_stock'] = sum(r['conservation']['lowest_stock'] < 0 for r in rows)
    tables = [features(np.array(r['hourly']), r['first_weekday']) for r in rows]
    transfer = across_environments(tables, features(crane_hours()[0], 2))
    whole = across_environments([t for t in tables for _ in range(2)], features(crane_hours()[0], 2))['measured_crane_blocks']
    flat = lambda k: [v for r in rows for v in r[k]]
    return dict(environments=len(rows), measured=measured,
        synthetic={k: spread([r[k] for r in rows]) for k in (*measured, 'peak_crane_load', 'mean_fill', 'highest_fill')},
        blocks_per_call=dict(measured=[cargo['blocks_per_call'][w]['p50'] for w in ('discharge', 'load')], synthetic_median=float(np.median(flat('blocks_per_call')))),
        busiest_block_of_call=dict(measured=[cargo['busiest_block_share_of_call'][w]['p50'] for w in ('discharge', 'load')], synthetic_median=round(float(np.median(flat('busiest_block_of_call'))), 3)),
        conservation=broken | dict(boxes=sum(r['conservation']['boxes'] for r in rows), exits=sum(r['conservation']['exits'] for r in rows),
                                   highest_stock_share=max(r['conservation']['highest_stock_share'] for r in rows), passed=not any(broken.values())),
        rejected_draws=dict(sum((Counter(r['rejected']) for r in rows), Counter())),
        G1=dict(fitted_on_all_environments=whole, half_split=transfer, passed=whole['error_reduction'] >= .05))


def plan_row(i):
    from icrl_environments import CAL, read
    from yard_rl.v7.stage import cargo_flow as F
    env = F.sample_environment('train', i, read(CAL / 'bank.json'))
    flow = env['flow']
    out = ((flow['box_kind'] == F.IMPORT) & (flow['out_day'] >= 0) & (flow['out_day'] < env['days'])).sum()
    calls = (flow['call_day'] >= 0) & (flow['call_day'] < env['days'])
    return skew(env['trucks']) | dict(pickup_share=float(out / env['trucks'].sum()), quay_moves_per_day=float(flow['moves'][calls].sum() / env['days']),
                                      draws=1 + env['attempt'])


def prior(pool):
    rows = list(pool.map(plan_row, range(300), chunksize=5))
    measured, out = inputs_report()['measured'], {}
    for k in rows[0]:
        x = np.array([r[k] for r in rows])
        m = measured.get(k)
        out[k] = dict(p5=round(float(np.percentile(x, 5)), 3), p50=round(float(np.median(x)), 3), p95=round(float(np.percentile(x, 95)), 3), measured=m)
        if m is not None:
            out[k] |= dict(share_of_environments_below=round(float((x < m).mean()), 2), covered=bool(np.percentile(x, 5) <= m <= np.percentile(x, 95)))
    return dict(plans=len(rows), statistics=out, passed=all(v.get('covered', True) for v in out.values()))


def inputs_report():
    return load(OUT / 'inputs.json')


def times(m):
    m = np.asarray(m, float)
    return dict(p50=round(float(np.median(m)), 1), p90=round(float(np.percentile(m, 90)), 1), mean=round(float(m.mean()), 1),
                over_240min_share=round(float((m > 240).mean()), 4), maximum=round(float(m.max()), 1), n=len(m))


def load_curve(rows):
    """Median time at the block by the number of truck orders that reached the same block in the same clock hour."""
    count, bins = Counter((b, h) for b, h, _ in rows), defaultdict(list)
    for b, h, m in rows:
        n = count[b, h]
        bins['1' if n == 1 else '2-3' if n <= 3 else '4-6' if n <= 6 else '7-10' if n <= 10 else '11+'].append(m)
    return {k: dict(p10=round(float(np.percentile(bins[k], 10)), 1), p50=round(float(np.median(bins[k])), 1),
                    p90=round(float(np.percentile(bins[k], 90)), 1), n=len(bins[k])) for k in ('1', '2-3', '4-6', '7-10', '11+') if bins[k]}


def outcome_row(key):
    rule, name = key
    folder = ROOT / rule / name
    rows = [json.loads(line) for line in gzip.open(folder / 'trucks.jsonl.gz', 'rt', encoding='utf-8')]
    rows = [r for r in rows if r['day'] >= 1]                   # the first day only connects the starting yard
    plan, ships, doc = defaultdict(float), load(folder / 'ships.json'), document(name)
    place = {e['job_id']: e['block'] for e in doc['schedule']}
    for r in (r for v in doc['vessels_by_day'].values() for r in v):
        plan[r['ship']] = max(plan[r['ship']], r['start_s'] + r['moves'] * r['cadence_s'])
    return dict(rule=rule, name=name, total=[r['seconds'] / 60 for r in rows], travel=[(r['block'] - r['gate']) / 60 for r in rows],
                at_block=[(r['finish'] - r['block']) / 60 for r in rows], service=[(r['finish'] - r['start']) / 60 for r in rows],
                near=[(name + place[r['job']], int(r['block'] // 3600), (r['finish'] - r['block']) / 60) for r in rows],
                truck_hours=sum(r['seconds'] for r in rows) / 3600, ship_hours=sum(s['seconds'] for s in ships if s['day'] >= 1) / 3600,
                orders_per_day=len(rows) / (rows[-1]['day'] or 1), complete=load(folder / 'done.json')['complete'],
                quay_over_plan=[(s['finish'] - s['start']) / max(60., plan[s['ship']] - s['start']) for s in ships])


def measured_times():
    at = lambda v: dt.datetime.fromisoformat(v) if v else None
    total, travel, block, near = [], [], [], []
    for path in sorted(glob.glob('오더데이터/기사/방문/visits_*.csv')):
        with open(path, encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                gate, enter, done = at(r['gate_in_time']), at(r['enter_block_time']), at(r['job_done_time'])
                if r['status'] == 'cancelled' or not r['enter_block_loc'] or not (gate and enter and done and gate <= enter <= done):
                    continue
                total.append((done - gate).total_seconds() / 60)
                travel.append((enter - gate).total_seconds() / 60)
                block.append((done - enter).total_seconds() / 60)
                near.append((r['enter_block_loc'].split('-')[0], enter.replace(minute=0, second=0), block[-1]))
    return dict(at_block_by_hourly_orders=load_curve(near), total=times(total), travel=times(travel), at_block=times(block))


def outcomes(pool):
    names = sorted(p.parent.name for p in INPUTS.glob('validation-*/input.json'))
    names = [n for n in names if all((ROOT / r / n / 'done.json').exists() for r in ('fcfs', 'spt'))]
    rows = list(pool.map(outcome_row, [(r, n) for r in ('fcfs', 'spt') for n in names]))
    result = dict(environments=len(names), measured=measured_times(), G0_limits=G0, rules={})
    for rule in ('fcfs', 'spt'):
        part = [r for r in rows if r['rule'] == rule]
        t = {k: times([v for r in part for v in r[k]]) for k in ('total', 'travel', 'at_block', 'service')}
        m = t['total']
        checks = dict(median=G0['median'][0] <= m['p50'] <= G0['median'][1], p90=m['p90'] <= G0['p90'], over_240min=m['over_240min_share'] <= G0['over_240min_share'])
        result['rules'][rule] = t | dict(all_complete=all(r['complete'] for r in part), quay_time_over_plan=times([v for r in part for v in r['quay_over_plan']]),
            at_block_by_hourly_orders=load_curve([v for r in part for v in r['near']]),
            G0=checks | dict(passed=all(checks.values())),
            by_environment={r['name']: {k: v for k, v in times(r['total']).items() if k != 'n'} | dict(orders_per_day=round(r['orders_per_day'])) for r in part})
    pair = {n: {r['rule']: r for r in rows if r['name'] == n} for n in names}
    cost = lambda r: r['truck_hours'] + VESSEL_TIME_WEIGHT * r['ship_hours']
    gain = lambda f: [round(100 * (f(v['spt']) / f(v['fcfs']) - 1), 2) for v in pair.values()]
    result['spt_against_fcfs_percent'] = {k: dict(mean=round(float(np.mean(v)), 2), lowest=min(v), highest=max(v)) for k, v in dict(
        truck_time=gain(lambda r: r['truck_hours']), quay_time=gain(lambda r: r['ship_hours']), weighted_cost=gain(cost)).items()}
    return result


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 8) as workers:
        value = dict(schema=f'cargo-flow-{sys.argv[1]}-v1', **dict(inputs=inputs, prior=prior, outcomes=outcomes)[sys.argv[1]](workers))
    (OUT / f'{sys.argv[1]}.json').write_text(json.dumps(value, ensure_ascii=False, indent=1) + '\n', encoding='utf-8', newline='\n')
    for k, v in value.items():
        print(k, json.dumps(v, ensure_ascii=False)[:1500])
