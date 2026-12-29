"""Random cargo-flow environments: vessel -> yard -> truck (YR-332-ed).

One environment draws hidden operating conditions, then propagates containers: vessel calls discharge boxes, each box
is stacked in a block, stays for a drawn time and leaves by truck or by a later vessel; export boxes arrive by truck
ahead of their vessel. Truck orders and block skew are results of that flow and are never drawn directly.
Physics, container conservation and time order are the same in every environment.

Sources of the ranges are listed per condition in the design (YR-332-ed section 3). Centres follow 269 measured vessel
calls and 13 truck days; the widths are assumptions.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
import random

import numpy as np

from .month import DAY_S, DayPlan
from ..world.integrated.vessel import VESSEL_CLASSES

SCHEMA = 'cargo-flow-environment-v1'
BLOCKS, SLOTS = 21, 1440
WARMUP_DAYS = 60                         # generated and discarded; what is left in the yard is the starting stock
LOOKAHEAD_DAYS = 30                      # later vessels whose export boxes already arrive inside the horizon
#: Truck orders per weekday relative to the busiest one (crane blocks, 13 days), Monday first.
WEEKDAY = np.array([.91, .89, 1.02, 1.09, 1.03, .82, .43]) / 1.09
CRANE_MOVES_PER_H = 40.                  # two cranes of one block
MAX_FILL = .895                          # the starting-stock generator needs less than 90% per block
MIN_GAP_S = 2 * 3600.                    # ASSUMED: planned stacking ends this long before the pickup or berthing day
CONNECTION_S = 6 * 3600.                 # ASSUMED: a transshipment box needs this long between two vessels
MAX_CALL_MOVES = VESSEL_CLASSES[-1].moves_range()[1]
#: Total moves of a call -> vessel class (midpoints between the class ranges).
CLASS_LIMITS = tuple((a.moves_range()[1] + b.moves_range()[0]) / 2 for a, b in zip(VESSEL_CLASSES, VESSEL_CLASSES[1:]))
RANGES = {'in': (.1, .8), 'out': (.8, 1.2)}                     # strength of the block preference
#: split -> (first seed, environments, days, preference range, curve-bank split)
SPLITS = {'train': (70000000, 1024, 7, 'in', 'train'), 'validation': (80000000, 16, 7, 'in', 'selection'),
          'test': (81000000, 16, 30, 'in', 'holdout'), 'test_out': (82000000, 4, 30, 'out', 'holdout')}
SEED_STEP = 100
SKEW_TRIES = 100                         # a skew no yard can hold after this many draws is replaced and counted
IMPORT, TRANSSHIP, EXPORT = range(3)
STAY, TRUCK, VESSEL = range(3)           # how a box leaves


@dataclass(frozen=True)
class Conditions:
    """Hidden from every policy. Dwell medians are in days, after the scale from Little's law."""

    calls_per_day: float
    call_moves: float
    size_cv: float
    gap_cv: float
    discharge_over_load: float
    transship_share: float
    target_fill: float
    pickup_median: float
    pickup_sigma: float
    gatein_median: float
    gatein_sigma: float
    transship_median: float
    transship_sigma: float
    block_preference: float
    zone_split: float
    stock_balance: float
    daily_noise: float
    one_curve: bool
    first_weekday: int

    @property
    def discharge(self):
        return self.call_moves * math.sqrt(self.discharge_over_load)

    @property
    def load(self):
        return self.call_moves / math.sqrt(self.discharge_over_load)


def draw_skew(rng, preference):
    """Conditions kept through every redraw: crowded blocks reject skewed yards more often than even ones."""
    return dict(block_preference=float(rng.uniform(*preference)), zone_split=float(rng.uniform(0, 1)), daily_noise=float(rng.uniform(.05, .3)))


def draw_conditions(rng, skew):
    u, log = rng.uniform, lambda a, b: float(np.exp(rng.uniform(math.log(a), math.log(b))))
    c = dict(calls_per_day=u(1.5, 5), call_moves=log(300, 900), size_cv=u(.6, 1.2), gap_cv=u(.5, 1.1),
             discharge_over_load=log(.7, 1.4), transship_share=u(.1, .5), target_fill=u(.35, .7),
             pickup_median=log(3, 12), pickup_sigma=u(.8, 1.7), gatein_median=log(2, 8), gatein_sigma=u(.5, 1.1),
             transship_median=log(4, 16), transship_sigma=u(.6, 1.2), stock_balance=u(0, 2),
             one_curve=bool(rng.random() < .5), first_weekday=int(rng.integers(7)), **skew)
    x, share = Conditions(**c), c['transship_share']
    mean = lambda k: c[k + '_median'] * math.exp(c[k + '_sigma'] ** 2 / 2)
    # Little's law: boxes in the yard = arrivals per day x mean stay. The drawn medians keep their ratios.
    stock = x.calls_per_day * (x.discharge * ((1 - share) * mean('pickup') + share * mean('transship'))
                               + max(0., x.load - x.discharge * share) * mean('gatein'))
    scale = x.target_fill * BLOCKS * SLOTS / stock
    for k in ('pickup', 'gatein', 'transship'):
        c[k + '_median'] *= scale
    return Conditions(**{k: v if isinstance(v, (bool, int)) else float(v) for k, v in c.items()})


def _sizes(rng, mean, cv, n):
    s = math.sqrt(math.log1p(cv * cv))
    return rng.lognormal(math.log(mean) - s * s / 2, s, n)


def _truck_day(rng, day, first_weekday, step):
    """Thin visits by weekday. A refused visit moves one day later (pickup) or earlier (gate-in), so order holds."""
    day = day.copy()
    todo = np.arange(len(day))
    for _ in range(28):
        todo = todo[rng.random(len(todo)) > WEEKDAY[(first_weekday + day[todo]) % 7]]
        if not len(todo):
            break
        day[todo] += step
    return day


def vessel_class(moves):
    return VESSEL_CLASSES[sum(moves > limit for limit in CLASS_LIMITS)]


def draw_calls(rng, c, days):
    """Vessel calls from the warm-up to the look-ahead: berth time, discharge, load and planned phases (seconds)."""
    end = days + LOOKAHEAD_DAYS
    n = int((WARMUP_DAYS + end) * c.calls_per_day * 2 + 50)
    gaps = rng.gamma(1 / c.gap_cv ** 2, c.gap_cv ** 2 / c.calls_per_day, n)
    berth = -WARMUP_DAYS + np.cumsum(gaps)
    berth = berth[berth < end] * DAY_S
    moves = np.stack([_sizes(rng, m, c.size_cv, len(berth)) for m in (c.discharge, c.load)], 1)
    moves = (moves * np.minimum(1, MAX_CALL_MOVES / moves.sum(1, keepdims=True))).astype(int)
    keep = moves.sum(1) > 0
    berth, moves = berth[keep], moves[keep]
    rate = np.array([vessel_class(m).sts * vessel_class(m).stream_moves_per_h / 3600. for m in moves.sum(1)])
    return berth, moves, berth + moves[:, 0] / rate, berth + moves.sum(1) / rate


def simulate_flow(rng, c, days):
    """Containers with block, entry and exit. Returns None and a reason when a physical limit is broken."""
    berth, moves, discharged, finished = draw_calls(rng, c, days)
    call_day = np.floor(berth / DAY_S).astype(int)
    # -- discharged boxes: type and planned stay
    call = np.repeat(np.arange(len(berth)), moves[:, 0])
    kind = np.where(rng.random(len(call)) < c.transship_share, TRANSSHIP, IMPORT)
    about = berth[call] + rng.random(len(call)) * (discharged - berth)[call]
    stay = np.where(kind == TRANSSHIP, rng.lognormal(math.log(c.transship_median), c.transship_sigma, len(call)),
                    rng.lognormal(math.log(c.pickup_median), c.pickup_sigma, len(call))) * DAY_S
    leave_day = np.floor((about + stay) / DAY_S).astype(int)
    imports = kind == IMPORT
    leave_day[imports] = _truck_day(rng, np.maximum(leave_day[imports], call_day[call[imports]] + 1), c.first_weekday, 1)
    # -- a transshipment box takes the first later vessel with room after its stay
    room, onward = moves[:, 1].copy(), np.full(len(call), -1)
    wish = np.maximum(about + stay, discharged[call] + CONNECTION_S)
    for i in sorted(np.flatnonzero(~imports), key=lambda i: wish[i]):
        k = int(np.searchsorted(berth, wish[i]))
        while k < len(berth) and not room[k]:
            k += 1
        if k < len(berth):
            room[k] -= 1
            onward[i] = k
    # -- the rest of each load comes by truck ahead of the vessel
    export_call = np.repeat(np.arange(len(berth)), room)
    lead = rng.lognormal(math.log(c.gatein_median), c.gatein_sigma, len(export_call)) * DAY_S
    last = np.floor((berth[export_call] - MIN_GAP_S) / DAY_S).astype(int) - 1
    gate_day = np.minimum(np.floor((berth[export_call] - lead) / DAY_S).astype(int), last)
    gate_day = np.maximum(-WARMUP_DAYS, _truck_day(rng, gate_day, c.first_weekday, -1))
    # -- day by day: choose blocks from preference and free space
    shared = rng.normal(size=BLOCKS)
    likes = np.stack([math.sqrt(1 - c.zone_split) * shared + math.sqrt(c.zone_split) * rng.normal(size=BLOCKS)
                      for _ in range(2)])
    n_in, n_ex = len(call), len(export_call)
    block, source_s = np.full(n_in + n_ex, -1), np.full(n_in + n_ex, np.nan)
    position = np.zeros(n_in, int)
    exits = np.zeros((WARMUP_DAYS + days, BLOCKS))
    stock, fill = np.zeros(BLOCKS), np.zeros((days + 1, BLOCKS))
    out_day = np.concatenate([np.where(imports, leave_day, np.where(onward >= 0, call_day[onward], 10 ** 6)),
                              call_day[export_call]])
    by_gate, gate_cut = np.argsort(gate_day, kind='stable'), None
    gate_cut = np.searchsorted(gate_day[by_gate], np.arange(-WARMUP_DAYS, days + 1))
    call_cut = np.concatenate([[0], np.cumsum(moves[:, 0])])
    quay = {}                                                   # (call, block) -> (first start, interval, moves)
    for d in range(-WARMUP_DAYS, days):
        weight = np.exp(c.block_preference * likes + c.daily_noise * rng.normal(size=(2, BLOCKS)))
        weight *= np.clip(1 - stock / SLOTS, .02, 1) ** c.stock_balance
        weight /= weight.sum(1, keepdims=True)
        new = []
        for k in np.flatnonzero(call_day == d):
            box = np.arange(call_cut[k], call_cut[k + 1])
            for zone, mask in enumerate((imports[box], ~imports[box])):
                block[box[mask]] = rng.choice(BLOCKS, int(mask.sum()), p=weight[zone])
            for b in np.unique(block[box]):
                row = box[block[box] == b]
                row = row[np.argsort(about[row], kind='stable')]
                start, step = _row_times(rng, berth[k], discharged[k], len(row))
                quay[int(k), int(b)] = start, step, len(row)
                source_s[row], position[row] = start + step * np.arange(len(row)), np.arange(len(row))
            late = box[imports[box]]
            out_day[late] = np.maximum(out_day[late], np.floor((source_s[late] + MIN_GAP_S) / DAY_S) + 1)
            new.append(box)
        i = d + WARMUP_DAYS
        gate = n_in + by_gate[gate_cut[i]:gate_cut[i + 1]]
        block[gate] = rng.choice(BLOCKS, len(gate), p=weight[1])
        new = np.concatenate(new + [gate]).astype(int)
        stock += np.bincount(block[new], minlength=BLOCKS)
        soon = new[out_day[new] < days]
        np.add.at(exits, (out_day[soon] + WARMUP_DAYS, block[soon]), 1)
        if d >= -1:                                             # stock at its highest: arrivals before departures
            fill[d + 1] = stock / SLOTS
        stock -= exits[i]
        if d == -1:
            fill[0] = stock / SLOTS
        if stock.max() > MAX_FILL * SLOTS or stock.min() < 0:
            return None, 'full_block' if stock.min() >= 0 else 'negative_stock'
    if fill.max() > MAX_FILL:
        return None, 'full_block'
    if fill[0].min() * SLOTS < 1:
        return None, 'empty_block'
    flow = dict(berth=berth, moves=moves, discharged=discharged, finished=finished, call_day=call_day,
                box_kind=np.concatenate([kind, np.full(n_ex, EXPORT)]), box_call=np.concatenate([call, np.full(n_ex, -1)]),
                position=np.concatenate([position, np.zeros(n_ex, int)]), block=block,
                enter_day=np.concatenate([call_day[call], gate_day]), out_day=out_day,
                out_call=np.concatenate([onward, export_call]), quay=quay, fill=fill)
    return flow, None


def _row_times(rng, start, end, moves):
    """Evenly spaced moves of one block inside the vessel's phase; the first one sits at a random fraction of a step."""
    step = (end - start) / (moves + 1)
    return start + rng.random() * step, step


def crane_load(flow, curves, days):
    """Planned moves per block and hour (trucks by the day's curve plus quay work)."""
    hours = np.zeros((BLOCKS, days * 24))
    truck_in = (flow['box_kind'] == EXPORT) & (flow['enter_day'] >= 0) & (flow['enter_day'] < days)
    truck_out = (flow['box_kind'] == IMPORT) & (flow['out_day'] >= 0) & (flow['out_day'] < days)
    trucks = np.zeros((BLOCKS, days))
    np.add.at(trucks, (flow['block'][truck_in], flow['enter_day'][truck_in]), 1)
    np.add.at(trucks, (flow['block'][truck_out], flow['out_day'][truck_out]), 1)
    hours += np.stack([trucks[:, d, None] * np.asarray(curves[d]) for d in range(days)], 1).reshape(BLOCKS, -1)
    quay = np.zeros_like(hours)
    for (k, b), (start, step, moves) in [*flow['quay'].items(), *flow['loading'].items()]:
        at = ((start + step * np.arange(1, moves + 1)) // 3600).astype(int)
        at = at[(at >= 0) & (at < days * 24)] if flow['call_day'][k] >= 0 else at[:0]
        np.add.at(quay[b], at, 1)
    return trucks, hours, quay


def plan_loading(rng, flow, days):
    """Loading rows per vessel and block, in the vessel's loading phase, for calls inside the horizon."""
    rows, order = {}, {}
    inside = np.flatnonzero((flow['out_call'] >= 0) & (flow['box_kind'] != IMPORT))
    k = flow['out_call'][inside]
    inside = inside[(flow['call_day'][k] >= 0) & (flow['call_day'][k] < days)]
    inside = inside[rng.permutation(len(inside))]
    key = flow['out_call'][inside] * BLOCKS + flow['block'][inside]
    inside, key = inside[np.argsort(key, kind='stable')], np.sort(key)
    for value, at, count in zip(*np.unique(key, return_index=True, return_counts=True)):
        k, b = divmod(int(value), BLOCKS)
        rows[k, b] = (*_row_times(rng, flow['discharged'][k], flow['finished'][k], int(count)), int(count))
        order[k, b] = inside[at:at + count]
    return rows, order


def sample_environment(split, index, bank, *, max_tries=5 * SKEW_TRIES):
    """Redraw volume, stays and calendar until the plan respects block space and crane capacity; rejections are counted."""
    first, count, days, preference, curve_split = SPLITS[split]
    if not 0 <= index < count:
        raise ValueError(f'{split} has {count} environments')
    seed, bank_curves, rejected = first + SEED_STEP * index, bank['splits'][curve_split], Counter()
    masses = np.array([c['hour_masses'] for c in bank_curves])
    masses = masses / masses.sum(1, keepdims=True)
    for attempt in range(max_tries):
        if attempt % SKEW_TRIES == 0:
            skew = draw_skew(np.random.default_rng([332, seed] if not attempt else [332, seed, 0, attempt]), RANGES[preference])
            rejected['skew'] += bool(attempt)
        rng = np.random.default_rng([332, seed, attempt])
        c = draw_conditions(rng, skew)
        flow, reason = simulate_flow(rng, c, days)
        if flow is None:
            rejected[reason] += 1
            continue
        chosen = rng.integers(len(masses), size=days)
        if c.one_curve:
            chosen[:] = chosen[0]
        flow['loading'], flow['load_boxes'] = plan_loading(rng, flow, days)
        trucks, truck_hours, quay_hours = crane_load(flow, masses[chosen], days)
        peak = float((truck_hours + quay_hours).max() / CRANE_MOVES_PER_H)
        if peak > 1:
            rejected['crane_capacity'] += 1
            continue
        if trucks.sum(0).min() < 1:
            rejected['no_trucks'] += 1
            continue
        return dict(name=f'{split}-{index:04d}', seed=seed, split=split, days=days, attempt=attempt, conditions=c,
                    rejected=dict(+rejected), curves=[int(i) for i in chosen], curve_masses=masses[chosen],
                    peak_crane_load=peak, flow=flow, trucks=trucks)
    raise ValueError(f'{split}-{index}: no feasible environment in {max_tries} draws: {dict(rejected)}')


def starting_stock(seed, count, layout):
    """Real stacks with exactly `count[b]` boxes per block, from the generator every earlier stage used."""
    from .fixed_seed import initial_inventory
    from ..world.integrated.profiles import build_h21_profile
    from ..world.integrated.terminal_stream import OBS_24H, TerminalStreamParams, _background
    profile, scenarios = build_h21_profile(), {}
    for i, b in enumerate(layout.ids):
        params = TerminalStreamParams(load_4h=1, fill_ratio=(count[i] + .5) / SLOTS)
        scenario = _background(profile, seed + i, b, OBS_24H, params, 0)
        scenario.containers = {f'{b}-{c}': box for c, box in scenario.containers.items()}
        for c, box in scenario.containers.items():
            box.container_id = c
        if len(scenario.containers) != count[i]:
            raise ValueError(f'{b}: {len(scenario.containers)} starting boxes instead of {count[i]}')
        scenarios[b] = scenario
    return initial_inventory(dict(day0=dict(scenarios=scenarios)))


def build_document(env, *, within_hour, visit_link, layout=None):
    """Environment -> sealed fixed-cargo document that the replay reads, and an input report."""
    from .fixed_seed import FLOW_RULES, SCHEMA as DOCUMENT, as_audit_input, canonical_bytes, fixed_seed_audit
    from .orders import orders_from_schedule
    from .seed_inventory import enumerate_inventory
    from ..visit_link import link_fixed_month
    from ..world.integrated.yard_layout import terminal_layout
    layout = layout or terminal_layout()
    flow, days, seed, ids = env['flow'], env['days'], env['seed'], list(layout.ids)
    rng = random.Random(f'cargo-flow:document:{seed}')
    kind, block, enter, out = (flow[k] for k in ('box_kind', 'block', 'enter_day', 'out_day'))
    # -- names: starting boxes take stack positions at random, discharged boxes follow the engine's birth names
    start = np.flatnonzero((enter < 0) & (out >= 0) & (block >= 0))
    count = np.bincount(block[start], minlength=BLOCKS)
    stock, name = starting_stock(seed, count, layout), {}
    for i, b in enumerate(ids):
        places = [row['container_id'] for row in stock[b]]
        rng.shuffle(places)
        name.update(zip((int(x) for x in start[block[start] == i]), places))
    calls = [int(k) for k in np.flatnonzero((flow['call_day'] >= 0) & (flow['call_day'] < days))]
    ship = {k: f"D{flow['call_day'][k]:02d}-V{n:03d}" for n, k in enumerate(calls)}
    for x in np.flatnonzero((flow['box_call'] >= 0) & (enter >= 0) & (enter < days)):
        k, b = int(flow['box_call'][x]), ids[block[x]]
        name[int(x)] = f"IN_{b}:J-{ship[k]}-D-{b}-{flow['position'][x]:04d}"
    # -- truck orders
    schedule, plans = [], []
    for d in range(days):
        gate_in = np.flatnonzero((kind == EXPORT) & (enter == d))
        pickup = np.flatnonzero((kind == IMPORT) & (out == d))
        orders = [(int(x), 'GATE_IN') for x in gate_in] + [(int(x), 'GATE_OUT') for x in pickup]
        rng.shuffle(orders)
        plans.append(DayPlan(index=d, load=len(orders), label=f'{len(orders):,}', seed=seed + d, t0=d * DAY_S, n_days=days))
        schedule += _day_orders(seed + d, d, orders, block, ids, env['curve_masses'][d], within_hour, layout, name)
    contract = _notices(seed, schedule)
    # -- quay work: one row per vessel, direction and block
    vessels = {str(d): [] for d in range(days)}
    for k in calls:
        parts = [('DISCHARGE', 'D', b, row, None) for (j, b), row in flow['quay'].items() if j == k]
        parts += [('LOAD', 'L', b, row, flow['load_boxes'][k, b]) for (j, b), row in flow['loading'].items() if j == k]
        cls, day = vessel_class(int(flow['moves'][k].sum())), int(flow['call_day'][k])
        for n, (work, tag, b, (begin, step, moves), boxes) in enumerate(sorted(parts, key=lambda p: (p[1], p[2]))):
            row = dict(block=ids[b], cadence_s=float(step), day=day, dropped_peers=[], gt=cls.gt,
                       key=f'{ship[k]}-{tag}-{ids[b]}', moves=int(moves), ship=ship[k], start_s=float(begin), stream=n,
                       sts=cls.sts, type_offset=int(work == 'LOAD'), vessel_class=cls.name, vessel_id=ship[k][4:], work=work,
                       ship_rows=len(parts), ship_start_s=float(flow['berth'][k]))
            if boxes is not None:
                row['targets'] = [name[int(x)] for x in boxes]
            vessels[str(day)].append(row)
    schedule.sort(key=lambda e: (e['arrival_s'], e['job_id']))
    # -- a pickup has the size of its box
    size = {s['container']: s['size'] for s in enumerate_inventory(stock, schedule, vessels, seed)[0]}
    for e in schedule:
        if e['flow'] == 'GATE_OUT':
            e['size_ft40'] = size[e['target']] == 'FT40'
            e['size_class'] = [size[e['target']][2:], 'GP', None]
    link_fixed_month(seed, schedule, visit_link, layout)
    schedule.sort(key=lambda e: (e['arrival_s'], e['job_id']))
    document = dict(schema=DOCUMENT, seed=seed, rules=FLOW_RULES, days=[p.as_dict() for p in plans],
                    month_end_s=days * DAY_S, lead_mode='DGT', initial_inventory=stock, schedule=schedule,
                    vessels_by_day=vessels, reservation_contract=contract)
    document['sources'] = enumerate_inventory(stock, schedule, vessels, seed)[0]
    document['orders'] = [asdict(o) for o in orders_from_schedule(as_audit_input(document))[0].values()]
    document = json.loads(canonical_bytes(document))
    audit = fixed_seed_audit(document)
    if not audit['passed']:
        raise ValueError(f"{env['name']}: {audit['contract']['violations']}")
    if audit['planned_waiting_exits']:
        raise ValueError(f"{env['name']}: {audit['planned_waiting_exits']} boxes are asked for before they arrive")
    rows = [r for v in vessels.values() for r in v]
    report = dict(environment=dict(schema=SCHEMA, name=env['name'], seed=seed, split=env['split'], attempt=env['attempt'],
                                   rejected=env['rejected'], curves=env['curves'], conditions=asdict(env['conditions'])),
                  orders=len(schedule), days=document['days'], peak_crane_load=env['peak_crane_load'],
                  planned_fill=dict(mean=float(flow['fill'].mean()), minimum=float(flow['fill'].min()), maximum=float(flow['fill'].max())),
                  vessel_calls=len(calls), quay_moves=sum(r['moves'] for r in rows), quay_rows=dict(Counter(r['work'] for r in rows)),
                  planned_waiting_exits=audit['planned_waiting_exits'], max_planned_wait_s=audit['max_planned_wait_lower_bound_s'])
    return document, report


def _day_orders(seed, d, orders, block, ids, masses, within_hour, layout, name):
    """Entries of one day with the fields of the earlier stages; block, direction and box come from the flow."""
    from .dgt_lead import sample_dgt_lead_s
    from ..demand_profile import hourly_arrivals, within_hour_arrivals
    from ..world.integrated.scenario_gen import trunc_normal
    from ..world.integrated.terminal_stream import TerminalStreamParams, _clamp_travel, attach_bnct
    p, rng = TerminalStreamParams(load_4h=len(orders)), random.Random(f'cargo-flow:orders:{seed}')
    times = hourly_arrivals(seed, len(orders), [float(m) for m in masses])
    times, _ = within_hour_arrivals(seed, times, within_hour)
    rows, sigma = [], p.resid_travel_sigma_s
    for i, ((x, flow), t) in enumerate(zip(orders, times)):
        b, key = ids[block[x]], f'D{d:02d}-D-{i:05d}'
        base = layout.gate_to_block_s(b)
        e = dict(job_id=key, block=b, arrival_s=round(t, 3) + d * DAY_S, flow=flow, requested_flow=flow, fallback_reason=None,
                 target=name[x] if flow == 'GATE_OUT' else None, size_ft40=rng.random() < p.size_mix_ft40,
                 travel_s=_clamp_travel(base, max(-2 * sigma, min(2 * sigma, rng.gauss(0., sigma)))), travel_base_s=base,
                 exit_travel_s=trunc_normal(rng, p.exit_travel_mu_s, .12, lo=60.), day=d)
        attach_bnct(e)
        if flow == 'GATE_IN':
            name[x] = f'IN_{key}'
        e['con_no'] = name[x]
        e['lead_s'] = min(float(sample_dgt_lead_s(rng.random(), flow)), e['arrival_s'])
        rows.append(e)
    return rows


def _notices(seed, schedule):
    from ..appointment_contract import add_reservations
    from ..information_contract import NOTICE_SCHEMA
    from ..world.integrated.terminal_stream import TerminalStreamParams
    contract = add_reservations(schedule, seed=seed, sigma_s=TerminalStreamParams(load_4h=1).appt_adherence_sigma_s)
    for e in schedule:
        e['notice_schema'] = NOTICE_SCHEMA
    return contract | dict(announcement_grid=NOTICE_SCHEMA)
