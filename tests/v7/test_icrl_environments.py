"""Synthetic environments for in-context RL (YR-332-ec)."""
import json
import math
from pathlib import Path
import statistics

import pytest

from yard_rl.v7.demand_profile import SCHEMA, validate
from yard_rl.v7.stage import environments as E
from yard_rl.v7.stage.fixed_seed import RULES, fixed_seed_audit, rules_for
from yard_rl.v7.world.integrated.terminal_stream import TerminalStreamParams, distribution_vector
from yard_rl.v7.world.integrated.yard_layout import terminal_layout

CAL = Path(__file__).parents[2] / 'outputs/reports/yr332_confirmed_demand'


def read(path):
    return json.loads((CAL / path).read_text(encoding='utf-8'))


@pytest.fixture(scope='module')
def bank():
    return read('bank.json')


@pytest.fixture(scope='module')
def built(bank):
    env = E.sample_environment('train', 0, bank)
    within = dict(method='correlated_minutes', parameters=read('confirmed/multiscale-minute-calibration.json')['parameters'])
    make = lambda: E.build_environment(env, bank, within_hour=within, visit_link=read('confirmed/visit-link.json'))
    return env, make(), make()


def test_defaults_keep_uniform_blocks_and_old_rules():
    layout = terminal_layout()
    p = distribution_vector(layout, TerminalStreamParams(load_4h=100))
    assert set(p.values()) == {1 / len(layout.ids)}
    assert rules_for() is RULES and rules_for(0.) is RULES
    assert rules_for(86400.)['name'] == 'fixed-cargo-v3'


def test_block_shares_are_checked():
    layout = terminal_layout()
    with pytest.raises(ValueError):
        distribution_vector(layout, TerminalStreamParams(load_4h=1, block_shares=(('Y01', 1.),)))
    with pytest.raises(ValueError):
        validate(dict(schema=SCHEMA, block_shares={'Y01': -1.}), day_s=86400.)


def test_environments_are_reproducible_distinct_and_within_capacity(bank):
    seeds = set()
    for split, (_, count, days, ranges, _) in E.SPLITS.items():
        for i in range(count):
            env = E.sample_environment(split, i, bank)
            assert i >= 2 or env == E.sample_environment(split, i, bank)
            assert len(env.loads) == len(env.block_shares) == days and env.peak_utilization <= 1
            assert all(math.isclose(sum(p), 1) for p in env.block_shares)
            low, high = E.RANGES[ranges]['cv']
            assert low <= env.cv <= high
            realised = sum(statistics.pstdev(p) * 21 for p in env.block_shares) / days
            assert abs(realised - env.cv) < 1e-6
            seeds |= {env.seed + 1000 * k for k in range(days + 22)}
    assert len(seeds) == sum(n * (d + 22) for _, n, d, _, _ in E.SPLITS.values())      # no shared random streams


def test_same_environment_gives_the_same_sealed_document(built):
    _, (a, _), (b, _) = built
    assert a == b and fixed_seed_audit(a)['passed']


def test_orders_follow_the_drawn_conditions(built):
    env, (doc, report), _ = built
    days = [0] * len(env.loads)
    blocks = [[0] * 21 for _ in env.loads]
    for e in doc['schedule']:
        d = int(e['arrival_s'] // 86400)
        days[d] += 1
        blocks[d][int(e['block'][1:]) - 1] += 1
    assert tuple(days) == env.loads
    for d, row in enumerate(blocks):
        assert all(abs(n - env.loads[d] * p) <= 1 for n, p in zip(row, env.block_shares[d]))
    pickups = sum(e['flow'] == 'GATE_OUT' for e in doc['schedule']) / len(doc['schedule'])
    assert abs(pickups - env.gate_out_share) < .02


def test_no_truck_comes_for_a_box_that_is_not_there_yet(built):
    _, (doc, report), _ = built
    assert report['planned_waiting_exits'] == 0
    source = {s['container']: s for s in doc['sources']}
    for e in doc['schedule']:
        s = source.get(e.get('target'))
        if e['flow'] == 'GATE_OUT' and s['source_kind'] != 'INITIAL':
            # Linking one truck's jobs can move its entry inside the same clock hour.
            assert e['arrival_s'] - s['planned_source_s'] >= E.MIN_YARD_AGE_S - 3600


def test_vessel_plan_keeps_fleet_and_one_stream_per_block(built):
    env, (doc, _), _ = built
    from yard_rl.v7.stage.vessels import plan_streams, sample_day_vessels
    for d, rows in doc['vessels_by_day'].items():
        assert len({r['block'] for r in rows}) == len(rows)
        seed = env.seed + 1000 * (int(d) + 1)
        original = plan_streams(sample_day_vessels(seed), terminal_layout(), seed)
        assert sorted(r['moves'] for r in rows) == sorted(r['moves'] for r in original)
