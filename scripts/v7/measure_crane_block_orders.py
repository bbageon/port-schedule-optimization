"""Measured truck statistics for crane blocks only (YR-332-ed); corrects the block skew used in YR-332-ec.

The earlier figure fell back to the gate-in location when a truck had no block-entry record. Those trucks are mostly
empty-container visits to other yard areas, one of which holds about 10% of all visits. Here a visit counts only
when it has a block-entry record. Aggregates only; block names stay local.
"""
from __future__ import annotations

import collections
import csv
import datetime as dt
import glob
import json
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = ['scripts/v7']
from compare_synthetic_fidelity import block_dispersion  # noqa: E402
from probe_context_information import measured, score  # noqa: E402

OUT = Path('outputs/reports/yr332_random_generator/crane-block-orders.json')
BASE, DAYS = dt.datetime(2026, 10, 28), 13


def shape(x):
    day = x.reshape(len(x), -1, 24).sum(2).T                                  # days x blocks
    s = day / day.sum(1, keepdims=True) * day.shape[1]
    return dict(blocks=len(x), cv_per_day=round(float(s.std(1).mean()), 2), cv_13_days=round(float(day.sum(0).std() / day.sum(0).mean()), 2),
                busiest_over_mean=round(float(s.max(1).mean()), 2),
                next_day_correlation=round(float(np.mean([np.corrcoef(s[i], s[i + 1])[0, 1] for i in range(len(s) - 1)])), 2))


def crane_hours():
    """Hourly truck orders per crane block (blocks x hours), daily counts by direction, minutes to job done."""
    hour, way, minutes, seen, other = collections.Counter(), collections.Counter(), [], set(), 0
    for path in sorted(glob.glob('오더데이터/기사/방문/visits_*.csv')):
        with open(path, encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r['status'] == 'cancelled' or not r['gate_in_time'] or r['visit_id'] in seen:
                    continue
                seen.add(r['visit_id'])
                if not r['enter_block_loc']:
                    other += 1
                    continue
                t = dt.datetime.fromisoformat(r['gate_in_time'])
                h = int((t - BASE).total_seconds() // 3600)
                hour[r['enter_block_loc'].split('-')[0], h] += 1
                way[r['in_out'], h // 24] += 1
                if r['job_done_time']:
                    minutes.append((dt.datetime.fromisoformat(r['job_done_time']) - t).total_seconds() / 60)
    total = collections.Counter()
    for (b, _), n in hour.items():
        total[b] += n
    keep = [b for b, n in total.items() if n >= .005 * sum(total.values())]
    return np.array([[hour[b, h] for h in range(DAYS * 24)] for b in keep], float), way, minutes, other


def arrival_detail():
    """10-minute clustering per block and 40-foot share, for visits with and without a block-entry record."""
    events, size, seen = {True: [], False: []}, {True: [], False: []}, set()
    for path in sorted(glob.glob('오더데이터/기사/방문/visits_*.csv')):
        with open(path, encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r['status'] == 'cancelled' or not r['gate_in_time'] or r['visit_id'] in seen:
                    continue
                seen.add(r['visit_id'])
                crane, place = bool(r['enter_block_loc']), (r['enter_block_loc'] or r['gate_in_loc']).split('-')[0]
                if place:
                    events[crane].append(((dt.datetime.fromisoformat(r['gate_in_time']) - BASE).total_seconds(), place))
                if r['con_type'][:1] in ('2', '4'):
                    size[crane].append(r['con_type'][0] == '4')
    return {('crane_blocks' if k else 'elsewhere'): dict(clustering_10min=block_dispersion(events[k]), ft40_share=round(float(np.mean(size[k])), 3)) for k in events}


def main():
    x, way, minutes, other = crane_hours()
    day = [way['IN', d] + way['OUT', d] for d in range(DAYS)]
    dow = [(BASE.weekday() + d) % 7 for d in range(DAYS)]
    weekday = np.mean([n for n, w in zip(day, dow) if w < 5])
    m = np.array([v for v in minutes if v >= 0])
    result = dict(schema='crane-block-orders-v1', visits_with_block_entry=sum(day), visits_elsewhere=other,
        crane_blocks=shape(x), earlier_figure_with_other_areas=shape(measured()),
        orders_per_day=round(float(np.mean(day))), orders_per_weekday=round(float(weekday)),
        weekday_factor=[round(float(np.mean([n for n, w in zip(day, dow) if w == k]) / weekday), 2) for k in range(7)],
        pickup_share=round(sum(way['OUT', d] for d in range(DAYS)) / sum(day), 3),
        gate_in_to_job_done_min=dict(p50=round(float(np.median(m)), 1), p90=round(float(np.percentile(m, 90)), 1), mean=round(float(m.mean()), 1),
                                     over_240=round(float((m > 240).mean()), 4), n=len(m)),
        arrival_detail=arrival_detail(), hour_share=[round(float(v), 4) for v in x.reshape(len(x), -1, 24).sum((0, 1)) / x.sum()],
        history_information=dict(crane_blocks=score(x), earlier=score(measured())))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8', newline='\n')
    for k, v in result.items():
        print(k, json.dumps(v))


if __name__ == '__main__':
    main()
