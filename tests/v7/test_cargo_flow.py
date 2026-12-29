"""Random cargo-flow environments (YR-332-ed): reproducible, conserved, ordered, and spread over blocks."""
import copy
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import pytest

from yard_rl.v7.stage import cargo_flow as F
from yard_rl.v7.stage.container_contract import ContainerContractError
from yard_rl.v7.stage.fixed_seed import FLOW_RULES, RULES, canonical_bytes, fixed_seed_audit, rules_for

REPORTS = Path(__file__).parents[2] / 'outputs/reports'


def read(path):
    return json.loads((REPORTS / path).read_text(encoding='utf-8'))


@pytest.fixture(scope='module')
def bank():
    return read('yr332_confirmed_demand/bank.json')


@pytest.fixture(scope='module')
def built(bank):
    within = dict(method='correlated_minutes', parameters=read('yr332_confirmed_demand/confirmed/multiscale-minute-calibration.json')['parameters'])
    links = read('yr332_random_generator/crane-visit-link.json')
    make = lambda: F.build_document(F.sample_environment('train', 3, bank), within_hour=within, visit_link=links)
    return F.sample_environment('train', 3, bank), make(), make()


def quay_rows(document):
    return [r for rows in document['vessels_by_day'].values() for r in rows]


def test_same_seed_gives_the_same_bytes(built):
    _, first, second = built
    assert canonical_bytes(first[0]) == canonical_bytes(second[0]) and first[1] == second[1]


def test_audit_passes_and_older_rules_are_unchanged(built):
    document = built[1][0]
    audit = fixed_seed_audit(document)
    assert audit['passed'] and audit['planned_waiting_exits'] == 0 and document['rules'] == FLOW_RULES
    assert rules_for() is RULES
    wrong = copy.copy(document)
    wrong['rules'] = FLOW_RULES | {'quay_work': 'other'}
    with pytest.raises(ContainerContractError):
        fixed_seed_audit(wrong)


def test_document_follows_the_flow(built):
    env, (document, _), _ = built
    flow, days, orders = env['flow'], env['days'], Counter((e['day'], e['flow']) for e in document['schedule'])
    for d in range(days):
        assert orders[d, 'GATE_IN'] == ((flow['box_kind'] == F.EXPORT) & (flow['enter_day'] == d)).sum()
        assert orders[d, 'GATE_OUT'] == ((flow['box_kind'] == F.IMPORT) & (flow['out_day'] == d)).sum()
    inside = (flow['call_day'] >= 0) & (flow['call_day'] < days)
    moves = Counter()
    for r in quay_rows(document):
        moves[r['work']] += r['moves']
    assert moves['DISCHARGE'] == flow['moves'][inside, 0].sum()
    assert moves['LOAD'] <= flow['moves'][inside, 1].sum()       # early calls may load boxes from before the warm-up
    assert moves['LOAD'] >= .98 * flow['moves'][inside, 1].sum()


def test_each_call_is_spread_and_stays_inside_its_phase(built):
    env, (document, _), _ = built
    ships = defaultdict(list)
    for r in quay_rows(document):
        ships[r['ship']].append(r)
    for rows in ships.values():
        assert {r['ship_rows'] for r in rows} == {len(rows)} and len({r['ship_start_s'] for r in rows}) == 1
        assert len({(r['work'], r['block']) for r in rows}) == len(rows)
        planned = sum(r['moves'] for r in rows) / (rows[0]['sts'] * 27.5) * 3600
        last = max(r['start_s'] + r['moves'] * r['cadence_s'] for r in rows) - rows[0]['ship_start_s']
        assert min(r['start_s'] for r in rows) >= rows[0]['ship_start_s'] and last <= planned * 1.03 + 1
    big = [rows for rows in ships.values() if sum(r['moves'] for r in rows) >= 600]
    assert big and all(max(r['moves'] for r in rows) < .4 * sum(r['moves'] for r in rows) for rows in big)


def test_skew_conditions_survive_redraws(bank):
    for split, i in [('test_out', 0), ('train', 4), ('train', 5), ('train', 6)]:
        env = F.sample_environment(split, i, bank)
        assert 'skew' not in env['rejected']
        low, high = F.RANGES[F.SPLITS[env['split']][3]]
        assert low <= env['conditions'].block_preference <= high
        skew = F.draw_skew(np.random.default_rng([332, env['seed']]), (low, high))
        assert all(getattr(env['conditions'], k) == v for k, v in skew.items())
        assert env['peak_crane_load'] <= 1 and env['flow']['fill'].max() <= F.MAX_FILL and env['flow']['fill'].min() >= 0


def test_split_seeds_do_not_overlap():
    spans = sorted((first, first + F.SEED_STEP * count) for first, count, *_ in F.SPLITS.values())
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    assert all(days < F.SEED_STEP for _, _, days, *_ in F.SPLITS.values())


def test_littles_law_sets_the_mean_stay():
    c = F.draw_conditions(np.random.default_rng(0), F.draw_skew(np.random.default_rng(1), (.1, .8)))
    mean = lambda k: getattr(c, k + '_median') * np.exp(getattr(c, k + '_sigma') ** 2 / 2)
    boxes = c.calls_per_day * (c.discharge * ((1 - c.transship_share) * mean('pickup') + c.transship_share * mean('transship'))
                               + max(0, c.load - c.discharge * c.transship_share) * mean('gatein'))
    assert boxes == pytest.approx(c.target_fill * F.BLOCKS * F.SLOTS)
