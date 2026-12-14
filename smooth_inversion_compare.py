"""Conventional smooth 2-D MT inversion versus frozen observation-space rules.

Rebuild: python -B smooth_inversion_compare.py --workers 5
Replay saved models: python -B smooth_inversion_compare.py --replay --workers 5
With --check, compare the analytic Jacobian against centred differences.
No truth mask, template, classifier output or true cover enters invert().
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.ndimage import label

from smooth_operators import forward, roughness, X, Z, SHAPE, P, SCALE
from decision import DATA, raw, rows, models, periods, stations
from classify import CoreRule
from robust import Selective

SEED = 18                         # R2 demo.py default; one paired draw, not a risk estimate
CASES = ('M143', 'M111', 'B03_1')
TARGET = 1.020                    # near-unit discrepancy for the 816 raw scalars
TOL = .004
HOST = np.log(300.)
DAMP = .10
NAMES = {-1:'abstain', 0:'open', 1:'bridge'}


def inputs(seed=SEED):
    """Closest full-library pair plus first off-grid host gap with cover <90."""
    means = np.stack([raw(m)[[143, 111]] for m in ('TE', 'TM')], axis=1)
    with (DATA/'offgrid_design.csv').open(encoding='utf-8-sig', newline='') as fp:
        s = next(r for r in csv.DictReader(fp) if r['role']=='gap' and float(r['cover'])<90.)
    assert s['id'] == CASES[-1]
    with np.load(DATA/'offgrid.npz', allow_pickle=False) as a:
        q = np.flatnonzero(a['ids']==s['id']).item()
        # separate[0] changes the cover only: the survey is still centred.
        means = np.concatenate((means, a['separate'][0, q:q+1]))
    meta = [dict(models[i], cover=100.) for i in (143, 111)]
    meta.append({k:float(s[k]) if k in ('rho','z','h','g','seam','cover','label')
                 else s[k] for k in s})
    noise = np.random.default_rng(seed).standard_normal(means.shape[1:])
    return means, means+noise*SCALE, meta


def rms(vector):
    return float(np.sqrt(np.mean(np.square(vector))))


def choose_step(J, r, m, Q, damping, target):
    """Linearized discrepancy principle, with damping on the increment.

    Solve min ||r + J d||² + alpha ||D(m+d-m_host)||² + tau ||d||².
    A generalized eigenbasis evaluates the full regularization path cheaply.
    Relax the requested discrepancy when the local linearization cannot reach it.
    """
    gram = J.T@J
    grad = J.T@r
    vals, V = eigh(gram+damping*np.eye(P), Q, check_finite=False)
    g, h = V.T@grad, V.T@(Q@(m-HOST))
    R = V.T@V
    ss = float(r@r)

    def coeff(a):
        return -(g+a*h)/(vals+a)

    def residual2(a):
        b = coeff(a)
        return ss+2*(b@g)+b@(vals*b)-damping*(b@R@b)

    floor = residual2(0.)
    requested = max(len(r)*target**2, floor+.04*max(0., ss-floor))
    grid = np.r_[0., np.logspace(-9, 7, 81)]
    acceptable = np.flatnonzero([residual2(a)<=requested+1.e-9 for a in grid])
    k = int(acceptable[-1]) if len(acceptable) else 0
    if k == len(grid)-1 or residual2(grid[k])>requested:
        alpha = grid[k]
    else:
        alpha = brentq(lambda a:residual2(a)-requested, grid[k], grid[k+1], xtol=1.e-12)
    direction = V@coeff(alpha)
    slope = (grad+alpha*Q@(m-HOST))@direction
    return direction, float(alpha), float(slope)


def invert(observation, pool, target=TARGET, maxiter=26):
    """All periods, stations and both modes, independent errors. No truth input."""
    cover = float(np.exp(observation[:, :9, :, 0].mean()))
    D = roughness()
    Q = D.T@D
    m = np.full(P, HOST)
    hist = []
    def evaluate(point):
        forecast, jac = forward(point, cover, pool, jacobian=True)
        r = ((forecast-observation)/SCALE).ravel()
        J = (jac/SCALE[None, None, None, :, None]).reshape(-1, P)
        return forecast, r, J, float(np.linalg.norm(D@(point-HOST)))
    y, r, J, rough = evaluate(m)
    n = 0
    tau = DAMP
    while True:
        score = rms(r)
        print(f'  step {n:02d}: WRMS {score:.7f}  roughness {rough:.6g}  '
              f'range {np.exp(m.min()):.4f} to {np.exp(m.max()):.3f}', flush=True)
        hist.append(dict(step=n, wrms=score, roughness=rough, rho_min=np.exp(m.min()),
                         rho_max=np.exp(m.max()), alpha_next='', tau_next='', fraction_next=''))
        # Do not take the first accidental crossing of the discrepancy.
        # Require two consecutive acceptable fits and a stable roughness.
        if (n and abs(score-target) <= TOL and abs(hist[-2]['wrms']-target)<=TOL
                and abs(hist[-2]['roughness']-rough) <= .01*rough):
            break
        if n >= maxiter:
            raise RuntimeError(f'No discrepancy convergence: {score}, target {target}')
        accepted = False
        for _ in range(5):
            dm, alpha, slope = choose_step(J, r, m, Q, tau, target)
            # Cap the move in natural-log units; retain a descent direction.
            fraction = min(1., 1.5/max(np.max(abs(dm)), 1.e-12))
            objective = r@r+alpha*rough**2
            for _ in range(7):
                trial = m+fraction*dm
                if trial.min() >= np.log(.05) and trial.max() <= np.log(5000.):
                    y1, r1, J1, rough1 = evaluate(trial)
                    if r1@r1+alpha*rough1**2 <= objective+2.e-4*fraction*slope:
                        accepted = True
                        break
                fraction *= .5
            if accepted:
                break
            tau *= 10.
        if not accepted:
            raise RuntimeError('Gauss-Newton line search failed')
        hist[-1].update(alpha_next=alpha, tau_next=tau, fraction_next=fraction)
        m, y, r, J, rough = trial, y1, r1, J1, rough1
        tau = max(DAMP, tau/2.)
        n += 1
    return m, cover, y, hist


def bottleneck(m):
    """Lowest maximum on any four-neighbour path between x=+/-3 km columns.

    Wings are represented by cells containing |x|=3 (+ side at a cell edge).
    Paths and endpoints are constrained to the 10--15 km target interval. The
    image topology is evaluated on cells, not interpolated colour contours.
    """
    rho = np.exp(m).reshape(SHAPE)[Z[1:]<=15]
    full = np.c_[rho[:, ::-1], rho]
    k = np.searchsorted(X, 3., side='right')-1
    def connected(q):
        groups, _ = label(full<=q)
        left = set(groups[:, len(X)-2-k])-{0}
        return bool(left.intersection(groups[:, len(X)-1+k]))
    levels = np.unique(full)
    a, b = -1, len(levels)-1
    while b-a>1:
        mid = (a+b)//2
        if connected(levels[mid]):
            b = mid
        else:
            a = mid
    return float(levels[b]), float(rho[:, 0].min())


def summarize(key, s, m, cover, y, obs, n):
    forced, group = CoreRule().classify(obs)
    select, flags = Selective().predict(obs)
    gate = 'residual' if flags['far'][0] else ('mixed' if flags['mixed'][0] else
            ('empty' if flags['empty'][0] else 'unanimous'))
    path, centre = bottleneck(m)
    r = (y-obs)/SCALE
    return dict(case=key, truth=NAMES[int(s['label'])], true_cover=s['cover'], fit_cover=cover,
                noise_seed=SEED, steps=n, n_data=r.size, wrms=rms(r), wrms_te=rms(r[0]),
                wrms_tm=rms(r[1]), wrms_short=rms(r[:, :9]), wrms_long=rms(r[:, 9:]),
                roughness=np.linalg.norm(roughness()@(m-HOST)), min_centre=centre,
                path_rho=path, image=NAMES[int(path<10.)], forced48=NAMES[forced],
                group48=group, screened147=NAMES[int(select[0])], reason=gate)


def check_jacobian(pool):
    """Independent centred differences in two directions, including a seam."""
    rng = np.random.default_rng(51879)
    m = np.log(5.)+rng.uniform(0., 3., P)
    terms = [10, 12, 14, 16]
    _, J = forward(m, 91., pool, jacobian=True, indices=terms)
    local = np.zeros(SHAPE)
    local[(Z[:-1]>=14.) & (Z[:-1]<15.), 0] = 1.
    results = []
    for name, v in [('random', rng.uniform(-1., 1., P)), ('seam', local.ravel())]:
        h = .002
        plus, minus = [forward(m+sign*h*v, 91., pool, indices=terms)[0] for sign in (1, -1)]
        fd = (plus-minus)/(2*h)/SCALE
        fit = (J@v)/SCALE
        for i, mode in enumerate(('TE', 'TM')):
            delta = np.linalg.norm(fd[i]-fit[i])/np.linalg.norm(fd[i])
            print('Jacobian', name, mode, 'relative error', delta, flush=True)
            assert delta < 5.e-4
            results.append(dict(direction=name, mode=mode, step=h, rel_error=delta,
                                norm_fd=np.linalg.norm(fd[i]), norm_adjoint=np.linalg.norm(fit[i])))
    rows('smooth_jacobian.csv', results)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers', type=int, default=5, choices=range(1, 7))
    ap.add_argument('--check', action='store_true', help='Also run centred derivative tests')
    ap.add_argument('--replay', action='store_true', help='Re-predict archived images, no inversion')
    ap.add_argument('--only', choices=CASES, help='Build one case; omit to write the summary')
    ap.add_argument('--plot-only', action='store_true')
    args = ap.parse_args()
    if args.plot_only:
        from upgrade_figures import smooth
        smooth()
        return
    start = time.perf_counter()
    truth, obs, meta = inputs()
    summary = []
    print(f'Noise WRMS {rms((obs[0]-truth[0])/SCALE):.7f}; {P} image parameters', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.check:
            check_jacobian(pool)
        for key, s, mean, data in zip(CASES, meta, truth, obs):
            if args.only and args.only != key:
                continue
            print('Case', key, flush=True)
            dest = DATA/f'smooth_{key}.npz'
            if args.replay:
                with np.load(dest, allow_pickle=False) as a:
                    np.testing.assert_allclose(a['observation'], data, rtol=0., atol=1.e-9)
                    m, cover, n = a['log_rho'], float(a['cover']), int(a['steps'])
                    y = forward(m, cover, pool)[0]
                    np.testing.assert_allclose(y, a['predicted'], rtol=0., atol=2.e-7)
            else:
                m, cover, y, trace = invert(data, pool)
                n = len(trace)-1
                rows(f'smooth_{key}_history.csv', trace)
                np.savez_compressed(dest, log_rho=m, observation=data, predicted=y, truth_mean=mean,
                                    x_edges=X, z_edges=Z, steps=n, cover=cover, seed=SEED,
                                    periods=periods, stations=stations, scales=SCALE)
            entry = summarize(key, s, m, cover, y, data, n)
            assert abs(entry['wrms']-TARGET)<=TOL
            print('PASS', entry, 'elapsed', round(time.perf_counter()-start, 2), flush=True)
            summary.append(entry)
    if not args.only and not args.replay:
        rows('smooth_summary.csv', summary)
        from upgrade_figures import smooth
        smooth()


if __name__ == '__main__':
    main()
