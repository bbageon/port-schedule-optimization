"""Synthetic operating environments for in-context RL (YR-332-ec, design YR-332-eb).

One environment is a terminal with hidden operating conditions: how orders spread over blocks, the weekday volume
level and the pickup share. The policy never receives them; it can only infer them from the block history.
Conditions are drawn environment -> day -> truck. Everything else (vessel fleet, crane physics, notice lead times)
stays with the existing stage. Values marked ASSUMED have no measured source.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import math
import random
import statistics

from .month import DAY_S, DayPlan, build_month, initial_stock_by_block, truck_net_by_block
from ..demand_profile import SCHEMA as DEMAND_SCHEMA

SCHEMA = 'icrl-environment-v1'
#: Measured orders per weekday relative to the Monday-Friday mean (13 days, 2026-10-28 to 11-09).
WEEKDAY = (.94, .89, 1.09, 1.05, .99, .64, .32)
DAY_PERSISTENCE = .85                   # measured correlation of block shares with the next day
CRANE_ORDERS_PER_H = 40.                # two cranes of one block (840 orders/h over 21 blocks)
SLOTS_PER_BLOCK = 1440
START_FILL = (.35, .75)                 # ASSUMED uniform per block: a quay stream moves 340-660 boxes in one block
MAX_FILL, MIN_FILL = .85, .20           # ASSUMED planned stock limits per block
HARD_MARGIN = .06                       # both limits may stretch this far when no block fits a 660-box stream
MIN_YARD_AGE_S = DAY_S                  # ASSUMED: incoming cargo leaves at least a day after its planned entry
RANGES = {'in': dict(cv=(.3, .9), weekday_orders=(2000., 4000.), gate_out_share=(.46, .69)),
          'out': dict(cv=(.9, 1.1), weekday_orders=(2000., 3000.), gate_out_share=(.46, .69))}
#: split -> (first seed, environments, days, condition range, curve-bank split)
SPLITS = {'train': (33300000, 64, 7, 'in', 'train'), 'validation': (43300000, 16, 7, 'in', 'selection'),
          'test': (53300000, 16, 30, 'in', 'holdout'), 'test_out': (63300000, 4, 30, 'out', 'holdout')}
SEED_STEP = 100000


@dataclass(frozen=True)
class Environment:
    """The hidden conditions plus the plan they imply. `block_shares[d][b]` sums to one per day."""

    name: str
    seed: int
    split: str
    cv: float
    weekday_orders: float
    gate_out_share: float
    first_weekday: int
    loads: tuple[int, ...]
    curves: tuple[int, ...]
    block_shares: tuple[tuple[float, ...], ...]
    peak_utilization: float
    rejected: int

    def as_dict(self):
        return dict(schema=SCHEMA, **asdict(self))


def day_shares(rng, cv, days, blocks):
    """Log-normal block weights: a fixed part per environment and a daily part (persistence = fixed / total).

    The log scale is solved so that the realised coefficient of variation, averaged over days, equals `cv`;
    21 blocks drawn at the textbook scale come out clearly less skewed than asked.
    """
    a, b = math.sqrt(DAY_PERSISTENCE), math.sqrt(1 - DAY_PERSISTENCE)
    fixed = [rng.gauss(0, 1) for _ in range(blocks)]
    score = [[a * m + b * rng.gauss(0, 1) for m in fixed] for _ in range(days)]

    def shares(scale):
        rows = [[math.exp(scale * z) for z in row] for row in score]
        return tuple(tuple(x / sum(w) for x in w) for w in rows)

    low, high = 0., 5.
    for _ in range(40):
        middle = (low + high) / 2
        realised = sum(statistics.pstdev(p) * blocks for p in shares(middle)) / days
        low, high = (middle, high) if realised < cv else (low, middle)
    return shares((low + high) / 2)


def sample_environment(split, index, bank, *, blocks=21, max_tries=1000):
    first, count, days, ranges, curve_split = SPLITS[split]
    if not 0 <= index < count:
        raise ValueError(f'{split} has {count} environments')
    curves = bank['splits'][curve_split]
    seed = first + SEED_STEP * index
    rng = random.Random(f'icrl:env:{seed}')
    r = RANGES[ranges]
    cv, out = rng.uniform(*r['cv']), rng.uniform(*r['gate_out_share'])
    for rejected in range(max_tries):
        # Skew stays as drawn; only volume, calendar and blocks are redrawn, so strong skew is not filtered out.
        orders = rng.uniform(*r['weekday_orders'])
        weekday = rng.randrange(7)
        loads = tuple(round(orders * WEEKDAY[(weekday + d) % 7]) for d in range(days))
        chosen = tuple(rng.randrange(len(curves)) for _ in range(days))
        shares = day_shares(rng, cv, days, blocks)
        # Independent block draws: which block is busy carries no meaning across environments.
        peak = max(n * max(p) * max(curves[c]['hour_masses']) / CRANE_ORDERS_PER_H
                   for n, p, c in zip(loads, shares, chosen))
        if peak <= 1.:
            return Environment(f'{split}-{index:03d}', seed, split, cv, orders, out, weekday, loads, chosen,
                               shares, peak, rejected)
    raise ValueError('no environment within crane capacity')


def start_fill(seed, layout):
    rng = random.Random(f'icrl:start-fill:{seed}')
    return {b: rng.uniform(*START_FILL) for b in layout.ids}


def plan_vessels_by_stock(days, layout, truck_net, initial_stock, seed):
    """Put each quay stream on a block with room (discharge) or cargo (load), using planned stock only.

    Fleet, stream count, moves and start times are those of `sample_day_vessels`/`plan_streams`; only block and
    direction change. Direction keeps total planned stock near its start. At most one stream per block and day;
    blocks that had a stream yesterday are used last, so quay work does not pile up on one block.
    """
    from .vessels import plan_streams, sample_day_vessels
    from ..world.integrated.terminal_stream import OBS_24H
    rng = random.Random(f'icrl:vessel-blocks:{seed}')
    stock = {b: float(initial_stock[b]) for b in layout.ids}
    goal, yesterday, out, track = sum(stock.values()), set(), {}, []
    top, low = MAX_FILL * SLOTS_PER_BLOCK, MIN_FILL * SLOTS_PER_BLOCK
    for d in days:
        net = truck_net.get(d.index, {})
        rows = plan_streams(sample_day_vessels(d.seed, obs=OBS_24H), layout, d.seed, obs=OBS_24H)
        used, placed = set(), []
        for r in sorted(rows, key=lambda x: (-x['moves'], x['vessel_id'], x['stream'])):
            moves, balance = r['moves'], sum(stock.values()) - sum(net.values()) - goal
            room = {'DISCHARGE': {b: top - max(stock[b], stock[b] - net.get(b, 0)) - moves for b in layout.ids},
                    'LOAD': {b: stock[b] - max(0, net.get(b, 0)) - moves - low for b in layout.ids}}
            order = ('LOAD', 'DISCHARGE') if balance > 0 else ('DISCHARGE', 'LOAD')
            pick = None
            for fresh, slack in ((True, 0.), (False, 0.), (True, HARD_MARGIN), (False, HARD_MARGIN)):
                for work in order:
                    ok = [b for b in layout.ids if b not in used and room[work][b] >= -slack * SLOTS_PER_BLOCK
                          and not (fresh and b in yesterday)]
                    if ok:
                        best = sorted(ok, key=lambda b: -room[work][b])[:3]
                        pick = work, rng.choice(best)
                        break
                if pick:
                    break
            if pick is None:
                raise ValueError(f'day {d.index}: no block can take a stream of {moves} moves')
            work, b = pick
            used.add(b)
            stock[b] += moves if work == 'DISCHARGE' else -moves
            ship = f"D{d.index:02d}-{r['vessel_id']}"
            placed.append(dict(r, block=b, work=work, type_offset=0 if work == 'DISCHARGE' else 1, ship=ship,
                               day=d.index, key=f"{ship}-s{r['stream']}", start_s=float(r['start_s']) + d.t0))
        for b, v in net.items():
            stock[b] -= v
        yesterday = used
        track.append(dict(stock))
        out[d.index] = sorted(placed, key=lambda r: r['block'])
    return out, track


def build_environment(env, bank, *, within_hour, visit_link, layout=None):
    """Environment -> sealed fixed-cargo document (same schema the replay reads) and an input report."""
    from .fixed_seed import as_audit_input, build_fixed_seed, canonical_bytes, fixed_seed_audit
    from .orders import orders_from_schedule
    from .seed_inventory import enumerate_inventory
    from ..visit_link import link_fixed_month
    from ..world.integrated.yard_layout import terminal_layout
    import json
    layout = layout or terminal_layout()
    curves = bank['splits'][SPLITS[env.split][4]]
    n = len(env.loads)
    days = [DayPlan(index=i, load=v, label=f'{v:,}', seed=env.seed + 1000 * (i + 1), t0=i * DAY_S, n_days=n)
            for i, v in enumerate(env.loads)]
    profiles = [dict(schema=DEMAND_SCHEMA, gate_out_share=env.gate_out_share, within_hour=within_hour,
                     hour_counts=list(curves[c]['hour_masses']), block_shares=dict(zip(layout.ids, p)))
                for c, p in zip(env.curves, env.block_shares)]
    built = build_month(env.seed, days=days, layout=layout, fill_ratio=start_fill(env.seed, layout), demand_profiles=profiles)
    vessels, stock = plan_vessels_by_stock(days, layout, truck_net_by_block(built['schedule']),
                                           initial_stock_by_block(built), env.seed)
    document, _ = build_fixed_seed(built, vessels, seed=env.seed, min_yard_age_s=MIN_YARD_AGE_S)
    schedule = document['schedule']
    link_fixed_month(env.seed, schedule, visit_link, layout)
    schedule.sort(key=lambda e: (e['arrival_s'], e['job_id']))
    document['orders'] = [asdict(o) for o in orders_from_schedule(as_audit_input(document))[0].values()]
    document['sources'] = enumerate_inventory(document['initial_inventory'], schedule,
                                              document['vessels_by_day'], env.seed)[0]
    document = json.loads(canonical_bytes(document))
    audit = fixed_seed_audit(document)
    if not audit['passed']:
        raise ValueError(f"{env.name}: {audit['contract']['violations']}")
    fills = [v / SLOTS_PER_BLOCK for row in stock for v in row.values()]
    works = Counter(r['work'] for rows in vessels.values() for r in rows)
    report = dict(environment=env.as_dict(), orders=len(schedule), days=[d.as_dict() for d in days],
                  planned_fill=dict(mean=sum(fills) / len(fills), minimum=min(fills), maximum=max(fills)),
                  streams=dict(works), planned_waiting_exits=audit['planned_waiting_exits'],
                  max_planned_wait_s=audit['max_planned_wait_lower_bound_s'])
    return document, report
