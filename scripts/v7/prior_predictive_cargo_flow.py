"""Prior predictive check of the random cargo-flow generator (design YR-332-ed). No simulator, no training.

Draws operating conditions, propagates containers vessel -> yard -> truck/vessel by day, and compares the
resulting statistics with the measured ones. Trucks are never drawn directly: they follow from cargo.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = ['scripts/v7']
from measure_crane_block_orders import crane_hours  # noqa: E402
from probe_context_information import score  # noqa: E402

OUT = Path('outputs/reports/yr332_random_generator/prior-predictive.json')
B, SLOTS, WARM, DAYS = 21, 1440, 60, 14
WEEKDAY = np.array([.91, .89, 1.02, 1.09, 1.03, .82, .43]) / 1.09
#: crane blocks only, 13 days of trucks and 269 vessel calls; the yard fill was never measured
MEASURED = dict(orders_per_day=1838, pickup_share=.506, block_cv=.36, busiest_over_mean=1.49, next_day_corr=.81,
                vessel_moves_per_day=2.6 * 1118, history_information=.026, pickup_median=6.4, gatein_median=4.0, transship_median=9.0)


def draw(rng):
    """Conditions of one environment. Dwell medians are relative; Little's law fixes their common scale from the fill."""
    u, log = rng.uniform, lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))
    p = dict(calls_per_day=u(1.5, 5), call_size=log(300, 900), size_cv=u(.6, 1.2), gap_cv=u(.5, 1.1),
             discharge_over_load=log(.7, 1.4), yard_transship=u(.1, .5), fill=u(.35, .7),
             pickup_median=log(3, 12), pickup_sigma=u(.8, 1.7), gatein_median=log(2, 8), gatein_sigma=u(.5, 1.1),
             transship_median=log(4, 16), transship_sigma=u(.6, 1.2),
             block_preference=u(.1, .8), zone_mix=u(0, 1), stock_balance=u(0, 2), daily_noise=u(.05, .3),
             curve_family=u(0, 1), hour_noise=u(.1, .6))
    rate, ts = p['calls_per_day'] * p['call_size'], p['yard_transship']
    p['discharge'], p['load'] = p['call_size'] * p['discharge_over_load'] ** .5, p['call_size'] * p['discharge_over_load'] ** -.5
    mean = lambda k: p[k + '_median'] * np.exp(p[k + '_sigma'] ** 2 / 2)
    stock = p['calls_per_day'] * (p['discharge'] * ((1 - ts) * mean('pickup') + ts * mean('transship'))
                                  + max(0., p['load'] - p['discharge'] * ts) * mean('gatein'))
    scale = p['fill'] * B * SLOTS / stock
    for k in ('pickup', 'gatein', 'transship'):
        p[k + '_median'] *= scale
    return p


CURVES = np.array([c['hour_masses'] for c in json.loads(Path('outputs/reports/yr332_confirmed_demand/bank.json').read_text(encoding='utf-8'))['splits']['train']])
CURVES = CURVES / CURVES.sum(1, keepdims=True)
CURVE = CURVES.mean(0)                  # what a predictor may know in advance: the average day


def lognormal(rng, mean, cv, n):
    s = np.sqrt(np.log1p(cv * cv))
    return rng.lognormal(np.log(mean) - s * s / 2, s, n)


def gate_day(rng, day, forward):
    """Move a truck visit off low-volume weekdays (thinning); time order is kept by moving away from the vessel."""
    day = day.copy()
    todo = np.ones(len(day), bool)
    for _ in range(14):
        todo &= rng.random(len(day)) > WEEKDAY[day % 7]
        if not todo.any():
            break
        day[todo] += 1 if forward else -1
    return day


def features(x, first_weekday, weekday_known=True):
    """Next 6 h of one block from the present only (columns 1-3) or with its 3-day history (columns 4-5).

    With `weekday_known`, volumes are read relative to the usual level of their weekday, for both predictors.
    """
    level = np.repeat(WEEKDAY[(first_weekday + np.arange(x.shape[1] // 24)) % 7], 24) if weekday_known else np.ones(x.shape[1])
    raw, x = x, x / level
    c, y = (np.concatenate([np.zeros((len(v), 1)), v.cumsum(1)], 1) for v in (x, raw))
    t = np.arange(72, x.shape[1] - 5, 2)
    ahead = np.concatenate([[0], np.tile(CURVE, 3).cumsum()])
    season = np.broadcast_to(ahead[t % 24 + 6] - ahead[t % 24], (len(x), len(t)))
    same = sum(c[:, t - 24 * k + 6] - c[:, t - 24 * k] for k in (1, 2, 3)) / 3
    now = level[t]
    columns = (y[:, t + 6] - y[:, t], season * now, (c[:, t] - c[:, t - 1]) * now, (c[:, t] - c[:, t - 3]) * now, same * now,
               (c[:, t] - c[:, t - 72]) * season / 3 * now)
    return np.stack([v.ravel() for v in columns], 1)


def across_environments(tables, real):
    """One predictor for all environments, fitted on half of them; tested on unseen environments and measured days."""
    fit, out = np.concatenate(tables[::2]), {}
    for name, test in (('unseen_synthetic', np.concatenate(tables[1::2])), ('measured_crane_blocks', real)):
        error = []
        for cols in ([1, 2, 3], [1, 2, 3, 4, 5]):
            one = lambda r: np.c_[np.ones(len(r)), r[:, cols]]
            w = np.linalg.lstsq(one(fit), fit[:, 0], rcond=None)[0]
            error.append(float(np.abs(test[:, 0] - one(test) @ w).mean()))
        out[name] = dict(present_mae=round(error[0], 2), with_history_mae=round(error[1], 2), error_reduction=round(1 - error[1] / error[0], 3))
    return out


def generate(rng, p):
    T = WARM + DAYS
    gaps = rng.gamma(1 / p['gap_cv'] ** 2, p['gap_cv'] ** 2 / p['calls_per_day'], int(T * p['calls_per_day'] * 2 + 50))
    t = np.cumsum(gaps); t = t[t < T + 25]
    n_in = lognormal(rng, p['discharge'], p['size_cv'], len(t)).astype(int)
    n_out = lognormal(rng, p['load'], p['size_cv'], len(t)).astype(int)
    day_in = np.repeat(t.astype(int), n_in)
    kind = rng.random(len(day_in)) < p['yard_transship']
    stay = np.where(kind, rng.lognormal(np.log(p['transship_median']), p['transship_sigma'], len(day_in)),
                    rng.lognormal(np.log(p['pickup_median']), p['pickup_sigma'], len(day_in)))
    leave = np.floor(np.repeat(t, n_in) + stay).astype(int)
    leave[~kind] = gate_day(rng, leave[~kind], True)
    # Vessel loading: transshipped boxes first, trucks bring the rest ahead of the vessel.
    load_day = np.repeat(t.astype(int), (n_out * max(0., 1 - p['yard_transship'] * p['discharge_over_load'])).astype(int))
    lead = rng.lognormal(np.log(p['gatein_median']), p['gatein_sigma'], len(load_day))
    enter = gate_day(rng, np.maximum(0, np.floor(load_day - lead)).astype(int) + 700, False) - 700
    # groups: (enter day, exit day, by truck in, by truck out, zone class)
    groups = [(day_in[~kind], leave[~kind], 0, 1, 0), (day_in[kind], leave[kind], 0, 0, 1),
              (enter, np.maximum(load_day, enter), 1, 0, 1)]
    base = rng.normal(size=B)
    pref = np.stack([np.sqrt(1 - p['zone_mix']) * base + np.sqrt(p['zone_mix']) * rng.normal(size=B) for _ in range(2)])
    stock, exits = np.zeros(B), np.zeros((T + 400, B)); exits_t = np.zeros_like(exits)
    truck_in, fill = np.zeros((T, B)), np.zeros((T, B))
    order = [(np.argsort(g[0], kind='stable'), g) for g in groups]
    bounds = [(np.searchsorted(g[0][o], np.arange(T + 1)), o) for o, g in order]
    for d in range(T):
        noise = rng.normal(size=(2, B)) * p['daily_noise']
        free = np.clip(1 - stock / SLOTS, .02, 1)
        for (cut, o), g in zip(bounds, groups):
            idx = o[cut[d]:cut[d + 1]]
            if not len(idx):
                continue
            w = np.exp(p['block_preference'] * pref[g[4]] + noise[g[4]]) * free ** p['stock_balance']
            b = rng.choice(B, len(idx), p=w / w.sum())
            stock += np.bincount(b, minlength=B)
            if g[2]:
                truck_in[d] += np.bincount(b, minlength=B)
            out = np.minimum(np.maximum(g[1][idx], d), T + 399)
            np.add.at(exits, (out, b), 1)
            if g[3]:
                np.add.at(exits_t, (out, b), 1)
        stock -= exits[d]
        fill[d] = stock / SLOTS
    I, O = truck_in[WARM:], exits_t[WARM:T]
    orders = I + O
    share = orders / np.maximum(1, orders.sum(1, keepdims=True))
    corr = np.mean([np.corrcoef(share[i], share[i + 1])[0, 1] for i in range(DAYS - 1)])
    today = CURVES[rng.integers(0, len(CURVES), DAYS)]
    if p['curve_family'] < .5:                       # half of the terminals keep one habitual curve
        today = np.repeat(today[:1], DAYS, 0)
    noise = rng.gamma(1 / p['hour_noise'] ** 2, p['hour_noise'] ** 2, (B, DAYS, 24))
    mass = noise * today
    mass /= mass.sum(2, keepdims=True)
    hours = np.stack([rng.multinomial(int(orders[d, b]), mass[b, d]) for b in range(B) for d in range(DAYS)]).reshape(B, DAYS * 24).astype(float)
    moved = (n_in + n_out)[(t >= WARM) & (t < T)].sum() / DAYS
    return (features(hours, WARM % 7), features(hours, WARM % 7, False)), dict(orders_per_day=orders.sum(1).mean(), pickup_share=O.sum() / orders.sum(),
                block_cv=np.mean(share.std(1) * B), busiest_over_mean=np.mean(share.max(1) * B), next_day_corr=corr,
                vessel_moves_per_day=moved, history_information=score(hours)['error_reduction'], mean_fill=fill[WARM:].mean(), max_fill=fill[WARM:].max(),
                peak_crane_load=hours.max() / 40,
                pickup_median=p['pickup_median'], gatein_median=p['gatein_median'], transship_median=p['transship_median'])


def main():
    a = argparse.ArgumentParser(); a.add_argument('--n', type=int, default=200); a.add_argument('--seed', type=int, default=0)
    a = a.parse_args()
    rows = []
    for i in range(a.n):
        rng = np.random.default_rng([a.seed, i])
        p = draw(rng)
        table, stat = generate(rng, p)
        rows.append(dict(p, table=table, **{'stat_' + k: float(v) for k, v in stat.items()}))
    measured_hours = crane_hours()[0]                    # 2026-10-28 is a Wednesday
    ok = [r for r in rows if .2 <= r['stat_mean_fill'] <= .8 and r['stat_max_fill'] <= .95 and r['stat_peak_crane_load'] <= 1]
    report = dict(schema='prior-predictive-v1', drawn=len(rows), feasible=len(ok), warmup_days=WARM, days=DAYS, statistics={})
    for k in [k[5:] for k in rows[0] if k.startswith('stat_')]:
        x = np.array([r['stat_' + k] for r in ok]); m = MEASURED.get(k)
        report['statistics'][k] = dict(p5=round(float(np.percentile(x, 5)), 3), p50=round(float(np.median(x)), 3), p95=round(float(np.percentile(x, 95)), 3),
                                       measured=m, measured_percentile=None if m is None else round(float((x < m).mean()), 2))
    report['one_predictor_across_environments'] = {name: across_environments([r['table'][k] for r in ok], features(measured_hours, 2, k == 0))
                                                   for k, name in enumerate(('weekday_known', 'weekday_ignored'))}
    report['rejected_by'] = dict(low_fill=sum(r['stat_mean_fill'] < .2 for r in rows), high_fill=sum(r['stat_mean_fill'] > .8 for r in rows),
                                 full_block=sum(r['stat_max_fill'] > .95 for r in rows), crane=sum(r['stat_peak_crane_load'] > 1 for r in rows))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8', newline='\n')
    x = measured_hours; m = x.reshape(len(x), -1, 24).sum((0, 1)); m /= m.sum()
    print('curves', len(CURVES), 'measured vs average curve, total variation', round(float(np.abs(m - CURVE).sum() / 2), 3))
    print(json.dumps({k: v for k, v in report.items() if k != 'statistics'}))
    for k, v in report['statistics'].items():
        print(k, v)


if __name__ == '__main__':
    main()
