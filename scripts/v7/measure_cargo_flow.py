"""Measure how cargo flows between vessels, yard and trucks, to calibrate the synthetic-data prior (YR-332-ed).

Sources: 260 vessel manifests and the call index (about three months of 2026) joined with 13 days of truck visits.
Only aggregates are written; vessel, container and block names stay local.
"""
from __future__ import annotations

import collections
import csv
import datetime as dt
import glob
import json
import os
from pathlib import Path

import numpy as np

OUT = Path('outputs/reports/yr332_random_generator/cargo-flow.json')
H = 3600.


def rows(path):
    with open(path, encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def when(s):
    try:
        return dt.datetime.fromisoformat(s)
    except (TypeError, ValueError):
        return None


def q(x, digits=1):
    x = np.asarray(x, float)
    return {f'p{p}': round(float(np.percentile(x, p)), digits) for p in (5, 25, 50, 75, 95)} | dict(
        mean=round(float(x.mean()), digits), cv=round(float(x.std() / x.mean()), 2), n=len(x))


def by_day(days):
    c = collections.Counter(int(min(14, max(0, d))) for d in days)
    return [round(c[k] / len(days), 3) for k in range(15)]


def main():
    index = {r['key']: r for r in rows('오더데이터/선박/index.csv')}
    calls = sorted((when(r['atb']), when(r['atd']), float(r['dischargeTotalQnt'] or 0), float(r['loadingTotalQnt'] or 0))
                   for r in index.values() if when(r['atb']) and when(r['atd']))
    start = [c[0] for c in calls]
    gaps = [(b - a).total_seconds() / H for a, b in zip(start, start[1:])]
    hours = [(b - a).total_seconds() / H for a, b, _, _ in calls]
    daily = collections.Counter(s.date() for s in start)
    span = [min(daily) + dt.timedelta(d) for d in range((max(daily) - min(daily)).days + 1)]
    out_gate, trucks = {}, []
    for p in sorted(glob.glob('오더데이터/기사/방문/visits_*.csv')):
        for r in rows(p):
            if r['status'] != 'cancelled' and when(r['gate_in_time']):
                trucks.append((r['in_out'], r['con_no']))
                if r['in_out'] == 'OUT':
                    out_gate.setdefault(r['con_no'], []).append(when(r['gate_in_time']))
    kinds, dwell, lead, cargo = collections.Counter(), {}, {}, {'D': {}, 'L': {}}
    spread, top, block_hour, block_day = {'D': [], 'L': []}, {'D': [], 'L': []}, collections.Counter(), collections.Counter()
    for path in sorted(glob.glob('오더데이터/선박/양적하목록/*.csv')):
        call = index.get(os.path.splitext(os.path.basename(path))[0])
        berth, blocks = when(call['atb']) if call else None, {'D': collections.Counter(), 'L': collections.Counter()}
        for r in rows(path):
            way = r.get('loadDiscGbn')
            if way not in blocks or r['oprStatus'] != 'JOBDONE':
                continue
            kinds[way, r['ioTp']] += 1
            cargo[way][r['conNo']] = r['ioTp']
            entry, block = when(r['firstYardInTime']), r['yardLocation'].split('-')[0]
            if block:
                blocks[way][block] += 1
            if way == 'D' and entry and block:
                block_hour[block, entry.strftime('%Y%m%d%H')] += 1
                block_day[block, entry.date()] += 1
            if way == 'D' and entry:
                later = [t for t in out_gate.get(r['conNo'], ()) if t >= entry]
                if later:
                    dwell.setdefault(r['ioTp'], []).append((min(later) - entry).total_seconds() / 86400)
            if way == 'L' and entry and berth and berth > entry:
                lead.setdefault(r['ioTp'], []).append((berth - entry).total_seconds() / 86400)
        for way, c in blocks.items():
            n = sum(c.values())
            if n >= 100:
                spread[way].append(sum(v >= .02 * n for v in c.values()))
                top[way].append(max(c.values()) / n)
    share = lambda way: {k: round(v / sum(n for (w, _), n in kinds.items() if w == way), 3) for (w, k), v in kinds.items() if w == way}
    result = dict(schema='cargo-flow-v1', scope='one terminal; block layout differs from the simulated yard',
        calls=dict(n=len(calls), first=str(min(daily)), last=str(max(daily)), gap_h=q(gaps, 2),
                   per_day=q([daily[d] for d in span]), discharge=q([c[2] for c in calls], 0), load=q([c[3] for c in calls], 0),
                   berth_h=q(hours), moves_per_berth_h=q([(c[2] + c[3]) / h for c, h in zip(calls, hours) if h > 1])),
        cargo_share=dict(discharge=share('D'), load=share('L')),
        truck_share_by_cargo={w: {k: round(v / sum(1 for x, _ in trucks if x == w), 3) for k, v in collections.Counter(
            cargo['D' if w == 'OUT' else 'L'].get(c) or ('returned:' + cargo['D'][c] if c in cargo['D'] else 'unmatched')
            for x, c in trucks if x == w).items() if v >= 100} for w in ('OUT', 'IN')},
        truck_orders_per_day=round(len(trucks) / 13),
        dwell_days_until_truck={k: q(v, 2) | dict(by_day=by_day(v)) for k, v in dwell.items() if len(v) >= 500},
        lead_days_until_berth={k: q(v, 2) | dict(by_day=by_day(v)) for k, v in lead.items() if len(v) >= 500},
        blocks_per_call=dict(discharge=q(spread['D']), load=q(spread['L'])),
        busiest_block_share_of_call=dict(discharge=q(top['D'], 3), load=q(top['L'], 3)),
        discharge_per_active_block_hour=q(list(block_hour.values())), discharge_per_active_block_day=q(list(block_day.values())))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1) + '\n', encoding='utf-8', newline='\n')
    for k, v in result.items():
        print(k, json.dumps(v, ensure_ascii=False))


if __name__ == '__main__':
    main()
