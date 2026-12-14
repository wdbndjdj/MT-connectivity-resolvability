"""Five-period finite-strike benchmark on the original staggered Maxwell grid.

Run python -B strike_forward.py --workers 5 then python -B strike_sweep.py.
L below always denotes *full* strike length in km; H = L/2. A domain check
at long strikes separates end effects from the outer boundary.
No Monte Carlo draws are necessary. Number and ordering of jobs are fixed.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from fv3d_run import run, write, f

LENGTHS = (2., 4., 8., 10., 16., 20., 24., 32., 40., 48., 60., 80., 120., 160., np.inf)
PERIOD_INDICES = (12, 13, 14, 15, 16)
TOP = 10.  # depth to target top, km
CONFIG = {'fine': LENGTHS, 'base': LENGTHS, 'domain': (80., 120., 160., np.inf)}
# Diagnostic (not a statistical guarantee): transfer is satisfactory on the
# sampled grid only if BOTH truths have <=5% forced error and <=10% rejection.
MAX_WRONG, MAX_REJECT = .05, .10


def jobs(config):
    return [(config, mode, length, t)
            for length in reversed(CONFIG[config]) for t in reversed(PERIOD_INDICES)
            for mode in ('TM', 'TE')]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers', type=int, choices=range(1, 7), default=5)
    ap.add_argument('--only', choices=tuple(CONFIG))
    args = ap.parse_args()
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for config in ([args.only] if args.only else CONFIG):
            result = list(pool.map(run, jobs(config)))
            diagnostics, primary, receivers = zip(*result)
            solves = sum(diagnostics, [])
            assert len(solves) == 2*len(jobs(config))
            assert max(r['residual'] for r in solves) < 1.e-6
            for suffix, rows in [('solves', solves), ('primary', primary),
                                 ('stations', sum(receivers, []))]:
                write(f.DATA/f'strike_{config}_{suffix}.csv', rows)
            print('PASS', config, len(solves), 'Maxwell solutions; cumulative seconds',
                  round(time.perf_counter()-start, 2), flush=True)


if __name__ == '__main__':
    main()
