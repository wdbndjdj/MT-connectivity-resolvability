"""Exact Gaussian risks for the five-period finite-strike experiment.

Use independent 2-D TE (576 modes) and TM (refined FV) templates. The
infinite-strike limit of the edge operator is a separate discretization
control, not a replacement for the original two-dimensional templates.
No fitted strike, noise simulations or support of the 147-way rule are used.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'

import csv
import argparse
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, chndtr
from scipy.stats import chi2
from design import periods, stations
from fv3d import DATA, SIG
from fv3d_run import write
from fv3d_transfer import assess
from strike_forward import CONFIG, LENGTHS, PERIOD_INDICES, TOP, MAX_WRONG, MAX_REJECT

MODES = ('TE', 'TM', 'Joint')
BAND = periods[list(PERIOD_INDICES)]


def read(config, suffix):
    with (DATA/f'strike_{config}_{suffix}.csv').open(encoding='utf-8', newline='') as fp:
        return list(csv.DictReader(fp))


def key(r):
    t = int(np.argmin(abs(BAND-float(r['period_s']))))
    assert abs(BAND[t]-float(r['period_s']))<1.e-12
    return r['mode'], float(r['strike_km']), t


def load(config):
    """Return bias-corrected data [truth, period, site, channel] by mode and L."""
    table = read(config, 'primary')
    biases = {key(r):np.array([float(r[k+'_primary'])-float(r[k+'_exact'])
                              for k in ('lnrho', 'phase')]) for r in table}
    assert len(table)==len(biases)==len(CONFIG[config])*2*len(BAND)
    out = {(m, L):np.full((2, len(BAND), len(stations), 2), np.nan)
           for L in CONFIG[config] for m in MODES[:2]}
    for r in read(config, 'stations'):
        mode, L, t = key(r)
        i = np.flatnonzero(stations==float(r['x_km'])).item()
        yy = np.array([[float(r['lnrho_'+s]), float(r['phase_'+s+'_deg'])]
                       for s in ('open', 'floor')])
        assert np.max(abs(yy[1]-yy[0]-[float(r['delta_lnrho']), float(r['delta_phase_deg'])]))<1.e-10
        block = out[mode, L][:, t, i]
        assert np.isnan(block).all()
        block[:] = yy-biases[mode, L, t]
    for a in out.values():
        assert np.isfinite(a).all() and np.array_equal(a, a[:, :, ::-1])
    return out


def reference():
    q = {}
    for mode, fname, j in [('TE', 'te_anchor', 2), ('TM', 'tm_fine', 13)]:
        with np.load(DATA/(fname+'.npz'), allow_pickle=False) as data:
            assert list(data['ids'][[0, j]])==['M000', 'M013']
            q[mode, np.inf] = data['y'][[0,j]][:, list(PERIOD_INDICES)]
    return q


def vectors(q, mode, L):
    return np.hstack([(q[k, L]/SIG).reshape(2, -1)
                      for k in (MODES[:2] if mode=='Joint' else (mode,))])


def half_ball(r, sign):
    """Integrate nearest-template acceptance on one side of the midpoint.

    sign=+1 denotes the bridge side, sign=-1 denotes the open side.
    Used both for wrong-and-issued risk and to check the original union integral.
    """
    n, d = r['n'], r['template_d']
    q, a = chi2.ppf(.95, n), sign*r['projected_mean']
    lo, hi = max(0., a-12., d/2-np.sqrt(q)), min(a+12., d/2+np.sqrt(q))
    if lo>=hi:
        return 0.
    def integrand(x):
        u = q-(x-d/2)**2
        return np.exp(-.5*(x-a)**2)*chndtr(max(0.,u), n-1, r['orthogonal_nc'])/np.sqrt(2*np.pi)
    value, err = quad(integrand, lo, hi, points=[z for z in (a, d/2) if lo<z<hi],
                      epsabs=2.e-13, epsrel=2.e-10)
    assert err < 1.e-8
    return value


def risk(actual, pair, j):
    r = assess(pair, actual[j], j)
    bad = half_ball(r, 1-2*j)
    good = half_ball(r, 2*j-1)
    assert abs(bad+good-r['pass95'])<2.e-8
    assert r['wrong99_and_pass95']<=bad+2.e-8 and bad<=r['error']+2.e-8
    assert -1.e-9<=r['pass95']<=1.+1.e-9
    return dict(**r, abstain95=np.clip(1.-r['pass95'], 0., 1.),
                wrong_and_issued=bad, good_and_issued=good,
                error_if_issued=bad/r['pass95'] if r['pass95']>1.e-10 else '',
                mean_displacement=np.linalg.norm(actual[j]-pair[j]))


def analyse():
    runs = {k:load(k) for k in CONFIG}
    independent = reference()
    detail, summary, diagnostics, checks = [], [], [], []
    for cfg, y in runs.items():
        solves = read(cfg, 'solves')
        assert len(solves)==len(CONFIG[cfg])*2*len(BAND)*2
        def maximum(name):
            return max(float(r[name]) for r in solves)
        checks.append(dict(grid=cfg, solves=len(solves), max_residual=maximum('residual'),
                           max_iterations=int(maximum('iterations')), max_unknowns=int(maximum('unknowns')),
                           max_primary_sigma=max(float(r['max_error_sigma']) for r in read(cfg,'primary'))))
        for mode in MODES:
            for L in CONFIG[cfg]:
                actual = vectors(y, mode, L)
                d = np.linalg.norm(actual[1]-actual[0])
                params = dict(grid=cfg, mode=mode, full_km=L, half_km=L/2., aspect=L/(2*TOP))
                if cfg!='fine':
                    ref = vectors(runs['fine' if cfg=='base' else 'base'], mode, L)
                    drift = actual-ref
                    diagnostics.append(dict(**params, comparison='fine' if cfg=='base' else 'base',
                        open_change=np.linalg.norm(drift[0]), floor_change=np.linalg.norm(drift[1]),
                        relative_contrast=np.linalg.norm(drift[1]-drift[0])/np.linalg.norm(ref[1]-ref[0])))
                for source, fixed in [('2D',independent), ('edge',y)]:
                    pair = vectors(fixed, mode, np.inf)
                    a, b = [risk(actual, pair, j) for j in range(2)]
                    common = dict(**params, templates=source, matched_d=d, matched_error=ndtr(-d/2.))
                    detail.extend(dict(**common, truth=truth, **r) for truth,r in [('open',a),('bridge',b)])
                    p = (a['pass95']+b['pass95'])/2.
                    wrong = (a['wrong_and_issued']+b['wrong_and_issued'])/2.
                    worst = max(a['error'], b['error'])
                    reject = max(a['abstain95'], b['abstain95'])
                    summary.append(dict(**common, forced_error=(a['error']+b['error'])/2.,
                        open_error=a['error'], bridge_error=b['error'], worst_error=worst,
                        abstain=(a['abstain95']+b['abstain95'])/2., max_abstain=reject,
                        wrong_and_issued=wrong, error_if_issued=wrong/p if p>1.e-10 else '',
                        passes_both=int(worst<=MAX_WRONG and reject<=MAX_REJECT)))
    for which, tab in [('detail',detail), ('summary',summary), ('sensitivity',diagnostics), ('checks',checks)]:
        write(DATA/f'strike_{which}.csv', tab)
    for s in checks:
        print(s)
    for mode in ('TM','Joint'):
        print(mode, 'fine vs independent 2D: H(km), matched error, forced, open, bridge, '
              'reject, max reject, wrong and issued, pass')
        for r in summary:
            if (r['grid'],r['mode'],r['templates'])==('fine',mode,'2D'):
                print(' '.join('%.8g'%r[k] for k in
                      ('half_km','matched_error','forced_error','open_error','bridge_error',
                       'abstain','max_abstain','wrong_and_issued','passes_both')))
    print('PASS', len(detail), 'conditional transfers;', len(summary), 'balanced rows')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--no-plot', action='store_true')
    args = ap.parse_args()
    analyse()
    if not args.no_plot:
        from upgrade_figures import strike
        strike()
