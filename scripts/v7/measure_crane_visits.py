"""How many containers one truck visit handles, for visits that only touch crane blocks (YR-332-ed).

The earlier pattern table also counted visits to other yard areas. Output: the pattern table the generator reads.
"""
from collections import Counter
import json
from pathlib import Path
import sys

sys.path[:0] = ['src', 'scripts/v7']
import audit_visit_units as audit  # noqa: E402
from audit_visit_links import pattern_of  # noqa: E402

OLD = Path('outputs/reports/yr332_confirmed_demand/confirmed/visit-link.json')
OUT = Path('outputs/reports/yr332_random_generator/crane-visit-link.json')


def multi(patterns):
    n = sum(patterns.values())
    return round(sum(c for p, c in patterns.items() if sum(map(sum, p)) > 1) / n, 3)


def main():
    rows, _ = audit.load_rows()
    visits = audit.physical_visits(audit.gate_records([r for r in rows if r['gate_in_time']]), audit.MERGE_S)
    patterns, elsewhere = Counter(), 0
    for v in visits:
        if not all(r['enter_block_loc'] for r in v['rows']):
            elsewhere += 1
            continue
        p = pattern_of(v['rows'])
        if p and sum(s[0] for s in p) <= 2 and sum(s[1] for s in p) <= 2:
            patterns[p] += 1
    old = json.loads(OLD.read_text(encoding='utf-8'))
    before = Counter({tuple(tuple(s) for s in p['stops']): p['count'] for p in old['patterns']})
    spec = {k: old[k] for k in ('method', 'size_rule', 'order_rule')} | dict(
        patterns=[dict(stops=[list(s) for s in p], count=c) for p, c in sorted(patterns.items())],
        source=dict(task='YR-332-ed', visits=sum(patterns.values()), visits_elsewhere=elsewhere,
                    multi_container_visits=multi(patterns), earlier_multi_container_visits=multi(before)))
    OUT.write_text(json.dumps(spec, indent=1) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(spec['source']))


if __name__ == '__main__':
    main()
