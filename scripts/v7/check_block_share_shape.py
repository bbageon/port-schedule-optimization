"""Is the log-normal block-share assumption of the synthetic environments supported by 13 measured days? (YR-332-ec)

Aggregates only; block names stay local. Areas under 0.5 % of all orders are dropped, as in compare_synthetic_fidelity.
"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy import stats

sys.path[:0] = ['scripts/v7']
from probe_context_information import measured  # noqa: E402

OUT = Path('outputs/reports/yr332_icrl_environments/block-share-shape.json')


def main():
    day = measured().reshape(-1, 13, 24).sum(2)                    # blocks x days
    share = (day / day.sum(0)).mean(1)
    fits = {}
    for name, law in (('lognormal', stats.lognorm), ('gamma', stats.gamma), ('exponential', stats.expon), ('normal', stats.norm)):
        p = law.fit(share) if name == 'normal' else law.fit(share, floc=0)
        k = len(p) - (name != 'normal')
        fits[name] = dict(aic=round(float(2 * k - 2 * law.logpdf(share, *p).sum()), 1),
                          ks_distance=round(float(stats.kstest(share, law.cdf, args=p).statistic), 3))
    z = np.log((day + .5) / (day + .5).sum(0))                     # 0.5 keeps empty block-days finite
    between, within = z.mean(1).var(ddof=1), z.var(1, ddof=1).mean()
    fixed = between - within / 13
    out = dict(schema='block-share-shape-v1', blocks=len(share), days=13, fits=fits,
               shapiro_p_log_share=round(float(stats.shapiro(np.log(share)).pvalue), 3),
               shapiro_p_share=round(float(stats.shapiro(share).pvalue), 3),
               fixed_part_of_log_variance=round(float(fixed / (fixed + within)), 2))
    OUT.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
