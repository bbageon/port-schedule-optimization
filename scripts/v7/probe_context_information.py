"""Does a block's own history predict its next hours beyond the present state? (YR-332-eb)

Compares measured days with paper scenario A. Read-only; block names stay local.
Target: truck orders entering one block in the next 6 hours.
Present: arrivals of that block in the last hour and last 3 hours, plus the terminal's usual share of those 6 hours.
History: the same block's arrivals in the same 6 hours, averaged over the previous 3 days, and its 3-day total.
"""
from __future__ import annotations

import collections
import csv
import datetime as dt
import glob
import gzip
import json
from pathlib import Path

import numpy as np

OUT = Path('outputs/reports/yr332_in_context_design/context-information.json')
AHEAD, PAST = 6, 3


def measured():
    base, rows, seen = dt.datetime(2026, 10, 28), collections.Counter(), set()
    for path in sorted(glob.glob('오더데이터/기사/방문/visits_*.csv')):
        with open(path, encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r['status'] == 'cancelled' or not r['gate_in_time'] or r['visit_id'] in seen:
                    continue
                seen.add(r['visit_id'])
                block = (r['enter_block_loc'] or r['gate_in_loc']).split('-')[0]
                if block:
                    rows[block, int((dt.datetime.fromisoformat(r['gate_in_time']) - base).total_seconds() // 3600)] += 1
    total = collections.Counter()
    for (b, _), n in rows.items():
        total[b] += n
    keep = sorted(b for b, n in total.items() if n / sum(total.values()) >= .005)
    return np.array([[rows[b, h] for h in range(13 * 24)] for b in keep], float)


def synthetic(seed=12304301, low_volume_only=False):
    doc = json.load(gzip.open(f'build/yr332_joint_turnaround/confirmation/{seed}/month.json.gz', 'rt', encoding='utf-8'))
    blocks = sorted({e['block'] for e in doc['schedule']})
    x = np.zeros((len(blocks), 30 * 24))
    for e in doc['schedule']:
        x[blocks.index(e['block']), min(719, int(e['arrival_s'] // 3600))] += 1
    return x


def score(x):
    days = x.shape[1] // 24
    usual = x.reshape(len(x), days, 24).mean((0, 1))
    rows = []
    for d in range(PAST, days):
        for h in range(0, 24, 2):
            t = d * 24 + h
            if t + AHEAD > x.shape[1]:
                continue
            season = sum(usual[(h + k) % 24] for k in range(AHEAD))
            for b in range(len(x)):
                same = np.mean([x[b, t - 24 * k:t - 24 * k + AHEAD].sum() for k in range(1, PAST + 1)])
                rows.append((d, x[b, t:t + AHEAD].sum(), season, x[b, t - 1], x[b, t - 3:t].sum(), same, x[b, t - 72:t].sum()))
    r = np.array(rows)
    cut = PAST + (days - PAST) // 2
    fit, test = r[:, 0] < cut, r[:, 0] >= cut
    out = {}
    for name, cols in (('present', [2, 3, 4]), ('present_and_history', [2, 3, 4, 5, 6])):
        a = np.c_[np.ones(len(r)), r[:, cols]]
        w = np.linalg.lstsq(a[fit], r[fit, 1], rcond=None)[0]
        e = r[test, 1] - a[test] @ w
        out[name] = dict(r2=round(1 - (e @ e) / ((r[test, 1] - r[test, 1].mean()) ** 2).sum(), 3), mean_absolute_error=round(float(np.abs(e).mean()), 2))
    out['error_reduction'] = round(1 - out['present_and_history']['mean_absolute_error'] / out['present']['mean_absolute_error'], 3)
    return out | dict(test_rows=int(test.sum()), blocks=len(x), days=days)


if __name__ == '__main__':
    result = dict(schema='context-information-v1', measured=score(measured()), synthetic_A=score(synthetic()))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=1))
