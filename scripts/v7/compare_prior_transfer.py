"""Which synthetic source transfers better to measured crane blocks: ec environments or the random cargo-flow prior? (YR-332-ed)

A linear predictor of the next 6 h of block orders is fitted on synthetic data only and tested on 13 measured days.
"""
import glob
import gzip
import json
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = ['scripts/v7']
from measure_crane_block_orders import crane_hours  # noqa: E402
from prior_predictive_cargo_flow import across_environments, draw, features, generate  # noqa: E402

OUT = Path("outputs/reports/yr332_random_generator")


def ec_tables():
    for path in sorted(glob.glob('build/yr332_icrl/environments/train-*/month.json.gz')):
        doc = json.loads(gzip.open(path, 'rt', encoding='utf-8').read())
        env = json.loads((Path(path).parent / 'input.json').read_text(encoding='utf-8'))['environment']
        blocks, days = sorted({e['block'] for e in doc['schedule']}), len(env['loads'])
        x = np.zeros((len(blocks), days * 24))
        for e in doc['schedule']:
            h = int(e['arrival_s'] // 3600)
            if h < x.shape[1]:
                x[blocks.index(e['block']), h] += 1
        yield features(x, env['first_weekday'])


def random_tables(seed, n=250):
    for i in range(n):
        rng = np.random.default_rng([seed, i])
        table, s = generate(rng, draw(rng))
        if .2 <= s['mean_fill'] <= .8 and s['max_fill'] <= .95 and s['peak_crane_load'] <= 1:
            yield table[0]


if __name__ == '__main__':
    real, part = features(crane_hours()[0], 2), sys.argv[1]
    tables = list(ec_tables() if part == 'ec' else random_tables(int(part)))
    result = dict(source=part, environments=len(tables), **across_environments(tables, real))
    path = (OUT / f'transfer-{part}.json')
    path.write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(result))
