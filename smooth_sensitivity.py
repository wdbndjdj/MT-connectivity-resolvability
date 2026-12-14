"""Independent forward checks and perturbations of the three image comparisons.

The main study uses the pre-existing demonstration draw (seed 18). Noise
replays use the next four integers, without changing the discrepancy, mesh,
starting model, data standard deviations or acceptance criteria. These are
illustrations of sensitivity, NOT sampling-based estimates of population risk.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'

import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from smooth_inversion_compare import (inputs, invert, summarize, rms, forward,
                                      DATA, SCALE, CASES, rows, SEED, SHAPE)
from smooth_operators import X, Z


def refined(pool):
    result = []
    truth, observations, meta = inputs()
    for key, data, source in zip(CASES, observations, truth):
        with np.load(DATA/f'smooth_{key}.npz') as a:
            m, cover, y = a['log_rho'], float(a['cover']), a['predicted']
        fine = forward(m, cover, pool, level=2)[0]
        delta = (fine-y)/SCALE
        result.append(dict(case=key, wrms=rms((y-data)/SCALE), wrms_refined=rms((fine-data)/SCALE),
                      te_norm=np.linalg.norm(delta[0]), tm_norm=np.linalg.norm(delta[1]),
                      max_abs_sigma=np.max(abs(delta)), joint_norm=np.linalg.norm(delta)))
        print('Mesh replay', result[-1], flush=True)
    rows('smooth_refined.csv',result)


def extra(pool, cache=None):
    all_rows = []
    snapshots = []
    for seed in range(SEED+1, SEED+5):
        truth, observations, meta = inputs(seed)
        for key, s, data, mean in zip(CASES, meta, observations, truth):
            print('Seed', seed, key, flush=True)
            dest = None if cache is None else cache/f'seed{seed}_{key}.npz'
            if dest is not None and dest.is_file():
                with np.load(dest, allow_pickle=False) as a:
                    np.testing.assert_array_equal(data, a['obs'])
                    m, cover, y, n = a['m'], float(a['cover']), a['y'], int(a['n'])
            else:
                m, cover, y, history = invert(data, pool, maxiter=55)
                n = len(history)-1
                if dest is not None:
                    np.savez_compressed(dest, m=m, cover=cover, y=y, n=n, obs=data)
            row = summarize(key, s, m, cover, y, data, n)
            row.update(noise_seed=seed, noise_wrms=rms((data-mean)/SCALE))
            all_rows.append(row)
            snapshots.append((m,y,data))
            print('PASS', row, flush=True)
    rows('smooth_repeats.csv',all_rows)
    m, y, d = zip(*snapshots)
    np.savez_compressed(DATA/'smooth_repeats.npz',log_rho=m, predicted=y, observation=d,
                        seed=[r['noise_seed'] for r in all_rows],case=[r['case'] for r in all_rows],
                        x_edges=X,z_edges=Z)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,choices=range(1,7),default=5)
    parser.add_argument('--only',choices=('refined','extra'))
    from pathlib import Path
    parser.add_argument('--checkpoints',type=Path, help='Optional restart directory for a single unchanged code version')
    a = parser.parse_args()
    if a.checkpoints:
        a.checkpoints.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        if a.only!='extra':
            refined(pool)
        if a.only!='refined':
            extra(pool, a.checkpoints)


if __name__=='__main__':
    main()
