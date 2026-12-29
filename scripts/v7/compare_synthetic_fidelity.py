"""Compare the paper's synthetic 30-day inputs with 13 measured days (YR-332-dz).

Descriptive only: stored inputs and stored run results are read, no simulation is run.
Raw rows stay local; the output holds aggregates without vehicle, container or block names.

    ../yr331-env/Scripts/python.exe scripts/v7/compare_synthetic_fidelity.py
"""
from __future__ import annotations

import collections
import csv
import datetime as dt
import glob
import gzip
import json
import statistics as st
from pathlib import Path

CAL = Path('outputs/reports/yr332_confirmed_demand/confirmed')
INFO = Path('outputs/reports/yr332_gate_time_provenance/profile-confirmed.json')
MONTHS = Path('build/yr332_joint_turnaround/confirmation')
LEDGER = MONTHS / 'runs'
RUNS = Path('outputs/reports/yr332_confirmation/runs')
VISITS = '오더데이터/기사/방문/visits_*.csv'
OUT = Path('outputs/reports/yr332_synthetic_fidelity/summary.json')
SCENARIOS = {'A': 12304301, 'B': 12404401, 'C': 12504501}
JUDGED = range(2, 30)          # same day keys as the registered judgment
TAIL = 240                     # minutes; the monthly report also drops spans above 240 minutes
MAIN_BLOCK_SHARE = 0.005       # drop yard areas that hold under 0.5% of all measured orders


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def share(c):
    return [x / sum(c) for x in c]


def tv(a, b):
    """Share of arrivals that sit in different hours (0 = same curve)."""
    return sum(abs(x - y) for x, y in zip(a, b)) / 2


def quantiles(x):
    x = sorted(x)
    return {f'p{int(100 * p)}': round(x[int(len(x) * p)], 1) for p in (.1, .25, .5, .75, .9)} | {'mean': round(st.mean(x), 1), 'n': len(x)}


def dispersion(counts):
    m = st.mean(counts)
    return st.variance(counts) / m


def terminal_dispersion(times, width):
    """Variance / mean of arrivals per `width` seconds, averaged over hours with 60+ arrivals."""
    k, bins, hours = 3600 // width, collections.Counter(), collections.Counter()
    for t in times:
        bins[int(t // width)] += 1
        hours[int(t // 3600)] += 1
    return round(st.mean(dispersion([bins[h * k + i] for i in range(k)]) for h, n in hours.items() if n >= 60), 3)


def block_dispersion(events, width=600, least=6):
    """Same ratio for one block at a time - what a yard crane actually sees."""
    k, bins, hours = 3600 // width, collections.Counter(), collections.Counter()
    for t, b in events:
        bins[b, int(t // width)] += 1
        hours[b, int(t // 3600)] += 1
    return round(st.mean(dispersion([bins[b, h * k + i] for i in range(k)]) for (b, h), n in hours.items() if n >= least), 3)


def concentration(days, names):
    """Median day: busiest block and top-3 blocks relative to the block mean."""
    rows = []
    for c in days:
        v = sorted((c[b] for b in names), reverse=True)
        m = st.mean(v)
        rows.append((v[0] / m, st.mean(v[:3]) / m, st.pstdev(v) / m))
    return dict(zip(('busiest_over_mean', 'top3_over_mean', 'cv'), (round(st.median(x), 2) for x in zip(*rows))), blocks=len(names))


def span_summary(acc):
    out = {}
    for label, loads in [(str(n), [n]) for n in sorted(acc)] + [('at_most_5000', [n for n in acc if n <= 5000]), ('all', list(acc))]:
        rows = [r for n in loads for r in acc[n]]
        m = [r[0] for r in rows]
        tail = [r for r in rows if r[0] > TAIL]
        out[label] = quantiles(m) | dict(over_240min_share=round(len(tail) / len(m), 4), over_240min_part_of_total_time=round(sum(r[0] for r in tail) / sum(m), 3),
            over_240min_pickup_share=round(sum(r[2] == 'GATE_OUT' for r in tail) / max(1, len(tail)), 3),
            service_min_tail=round(st.mean(r[1] for r in tail), 1) if tail else None, service_min_rest=round(st.mean(r[1] for r in rows if r[0] <= TAIL), 1))
    return out


def measured():
    base = dt.datetime(2026, 10, 28)
    events, days, turn, sizes = [], [], collections.defaultdict(list), collections.Counter()
    seen = set()
    for path in sorted(glob.glob(VISITS)):
        day = collections.Counter()
        with open(path, encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r['status'] == 'cancelled' or not r['gate_in_time'] or r['visit_id'] in seen:
                    continue
                seen.add(r['visit_id'])
                gate = dt.datetime.fromisoformat(r['gate_in_time'])
                if r['con_type'][:1] in '24' and r['con_type']:
                    sizes[r['con_type'][0]] += 1
                block = (r['enter_block_loc'] or r['gate_in_loc']).split('-')[0]
                if block:
                    day[block] += 1
                    events.append(((gate - base).total_seconds(), block))
                if r['job_done_time']:
                    m = (dt.datetime.fromisoformat(r['job_done_time']) - gate).total_seconds() / 60
                    if 0 <= m:
                        turn[r['in_out']].append(m)
        days.append(day)
    total = sum(days, collections.Counter())
    n = sum(total.values())
    names = [b for b, c in total.items() if c / n >= MAIN_BLOCK_SHARE]
    keep = set(names)
    means = [st.mean(d[b] for b in names) for d in days]
    rel = [[d[b] / m for b in names] for d, m in zip(days, means)]
    every = sum(turn.values(), [])
    persist = [st.correlation(rel[i], rel[i + 1]) for i in range(len(rel) - 1)]
    return dict(concentration=concentration(days, names) | dict(orders_covered=round(sum(total[b] for b in names) / n, 3),
                                                                next_day_correlation=round(st.median(persist), 2)),
                block_dispersion_10min=block_dispersion([e for e in events if e[1] in keep]),
                ft40_share=round(sizes['4'] / sum(sizes.values()), 3),
                entry_to_done_min={k: quantiles(v) for k, v in turn.items()} | {'all': quantiles(every)}, entry_to_done_over_240min_share=round(sum(m > TAIL for m in every) / len(every), 4),
                entry_to_done_mean_capped_240=round(st.mean(min(m, TAIL) for m in every), 1))


def main():
    real = load(CAL / 'daily.json')['per_date']
    pooled = [sum(r['hour_counts'][h] for r in real) for h in range(24)]
    patterns = load(CAL / 'visit-link.json')['patterns']
    many = sum(p['count'] for p in patterns if sum(map(sum, p['stops'])) > 1) / sum(p['count'] for p in patterns)
    late = {}
    for flow, spec in load(INFO)['flows'].items():
        x = [e / 60 for e, _, n in spec['samples'] for _ in range(n)]
        late[flow] = quantiles(x) | {'over_60min': round(sum(abs(v) > 60 for v in x) / len(x), 3)}
    out = dict(schema='synthetic-fidelity-v1', real=dict(
        dates=[real[0]['date'], real[-1]['date']], orders=sum(r['orders'] for r in real),
        orders_by_date={r['date']: r['orders'] for r in real}, hour_share=[round(x, 4) for x in share(pooled)],
        day_to_day_curve_gap=round(st.median(tv(share(r['hour_counts']), share(pooled)) for r in real), 4),
        pickup_share=round(sum(r['orders'] * r['gate_out_share'] for r in real) / sum(r['orders'] for r in real), 3),
        multi_container_visits=round(many, 3), entry_minus_reservation_min=late) | measured(), synthetic={}, weighted_cost_es_vs_rule_pct={})
    cause, absent = collections.defaultdict(lambda: [0, 0]), collections.Counter()
    trucks = {arm: collections.defaultdict(list) for arm in ('rule', 'es')}
    for name, seed in SCENARIOS.items():
        doc = json.load(gzip.open(MONTHS / str(seed) / 'month.json.gz', 'rt', encoding='utf-8'))
        s = doc['schedule']
        hours, days = [0] * 24, collections.defaultdict(collections.Counter)
        for e in s:
            hours[int(e['arrival_s'] % 86400 // 3600)] += 1
            days[int(e['arrival_s'] // 86400)][e['block']] += 1
        quiet = {d['index'] for d in doc['days'] if d['load'] == 3500}
        q = [(e['arrival_s'], e['block']) for e in s if int(e['arrival_s'] // 86400) in quiet]
        gap = [abs(e['arrival_s'] - e['reserved_s']) / 60 for e in s]
        out['synthetic'][name] = dict(
            orders_per_day=round(len(s) / 30), hour_share=[round(x, 4) for x in share(hours)],
            curve_gap_to_real=round(tv(share(hours), share(pooled)), 4),
            pickup_share=round(sum(e['flow'] == 'GATE_OUT' for e in s) / len(s), 3),
            ft40_share=round(sum(e['size_ft40'] for e in s) / len(s), 3),
            multi_container_visits=round(sum('visit' in e for e in s) / len(s), 3),
            max_reservation_gap_min=round(max(gap), 1),
            concentration=concentration(days.values(), sorted({e['block'] for e in s})),
            at_3500_per_day=dict(dispersion_1min=terminal_dispersion([t for t, _ in q], 60),
                                 dispersion_10min=terminal_dispersion([t for t, _ in q], 600), block_dispersion_10min=block_dispersion(q)))
        loads = {d['index']: d['load'] for d in doc['days']}
        entry, source = {e['job_id']: e for e in s}, {x['container']: x for x in doc['sources']}
        moves = collections.Counter()
        for day, rows in doc['vessels_by_day'].items():
            for r in rows:
                moves[int(day), r['block']] += r['moves']
        month = {}
        for arm, acc in trucks.items():
            total = capped = 0.
            with gzip.open(LEDGER / f'{seed}-{arm}' / 'trucks.jsonl.gz', 'rt') as f:
                for line in f:
                    r = json.loads(line)
                    total += r['seconds'] / 60
                    capped += min(r['seconds'] / 60, TAIL)
                    if arm == 'rule' and r['day'] in JUDGED and loads[r['day']] <= 5000:
                        e = entry[r['job']]
                        long = r['seconds'] / 60 > TAIL
                        near = moves[r['day'], e['block']] + moves[r['day'] - 1, e['block']]
                        near = '0' if near == 0 else '1-400' if near <= 400 else '401-600' if near <= 600 else 'over_600'
                        cause[near][0] += long
                        cause[near][1] += 1
                        if long:
                            x = source[e['target']] if e['target'] else None
                            absent[x is not None and x['source_kind'] != 'INITIAL' and x['planned_source_s'] > r['gate']] += 1
                    if r['day'] in JUDGED:      # gate entry to job done, exit travel excluded (same span as measured)
                        acc[loads[r['day']]].append((r['seconds'] / 60, (r['finish'] - r['start']) / 60, r['flow']))
            ships = load(RUNS / f'{seed}-{arm}.json')['ship_minutes']
            month[arm] = (total + 67 * ships, capped + 67 * ships)
        out['weighted_cost_es_vs_rule_pct'][name] = dict(
            full=round(100 * (month['es'][0] / month['rule'][0] - 1), 2), trucks_capped_240=round(100 * (month['es'][1] / month['rule'][1] - 1), 2))
    out['rule_waits_over_240min_at_most_5000_per_day'] = dict(
        share_by_vessel_moves_in_block_today_and_yesterday={k: round(a / b, 4) for k, (a, b) in sorted(cause.items())},
        container_planned_to_arrive_after_the_truck=round(absent[True] / (absent[True] + absent[False]), 3))
    out['simulated_entry_to_done_min'] = {arm: span_summary(acc) for arm, acc in trucks.items()}
    out['es_minus_rule_mean_min'] = {}
    for label, keep in (('all', lambda n: True), ('at_most_5000', lambda n: n <= 5000)):
        x, y = ([m for n, v in trucks[arm].items() if keep(n) for m, _, _ in v] for arm in ('es', 'rule'))
        full, cap = st.mean(x) - st.mean(y), st.mean(min(m, TAIL) for m in x) - st.mean(min(m, TAIL) for m in y)
        out['es_minus_rule_mean_min'][label] = dict(rule_mean=round(st.mean(y), 1), full=round(full, 2),
            rule_mean_capped_240=round(st.mean(min(m, TAIL) for m in y), 1), capped_240=round(cap, 2))
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
