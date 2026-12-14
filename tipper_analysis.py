"""Surface TE tipper and deterministic Gaussian connectivity bounds.

Run: python -B tipper_analysis.py [--workers 17] [--reuse]
The data archive is self-contained for the magnetic fields. --reuse skips
only the PDE solves, checking input fingerprints and redoing the audits.
No fitting to observations, stochastic trials, or changes to the source data.
"""
import os
import sys
sys.dont_write_bytecode = True
PINS = dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
            NUMBA_NUM_THREADS="1", SOURCE_DATE_EPOCH="0")
os.environ.update(PINS)

import argparse
import csv
import hashlib
import inspect
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.optimize import root
from scipy.spatial.distance import cdist
from scipy.special import ndtr, roots_hermitenorm, softmax

import decision as dec
import forward_te as te
from design import models, periods, stations

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARCHIVE = DATA / "tipper_responses.npz"
VALIDATION = DATA / "tipper_validation.csv"
BOUNDS = DATA / "tipper_bounds.csv"
SUMMARY = DATA / "tipper_summary.json"
IDS = dec.ids
N = len(models)
CORE = dec.main
L = 96
COARSE, FINE = 192, 384
COVERS = (80., 120.)
SIGMA_T = (.02, .03, .05)
SIGMA_S = (0., .1, .2)
REP = ("M000", "M013", "M106", "M111", "M143")
INPUTS = ("design.py", "forward_te.py", "forward_tm.py", "pilot/mt2d_pair.py",
          "pilot/tm_fv.py", "data/models.csv", "data/te.npz", "data/te_check.npz",
          "data/tm.npz", "data/tm_fine.npz", "data/cover_library.npz")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest():
    return {name: sha(ROOT / name) for name in INPUTS}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_design():
    recorded = read_csv(DATA / "models.csv")
    require(len(recorded) == N == 147 and len(CORE) == 48, "wrong library size")
    for m, row in zip(models, recorded):
        require(all(type(v)(row[k]) == v for k, v in m.items()), m["id"])
    require(np.array_equal(CORE, [i for i, m in enumerate(models)
                                  if m["group"] in ("open", "main")]), "core mismatch")
    require(len(periods) == 17 and np.array_equal(stations, np.arange(-11, 12, 2)),
            "survey mismatch")
    for name, n in (("te", COARSE), ("te_check", FINE)):
        with np.load(DATA / (name + ".npz")) as d:
            require(d["L"] == L and d["n"] == n, "TE mesh mismatch")
    for name in ("tm", "tm_fine"):
        with np.load(DATA / (name + ".npz")) as d:
            require(np.array_equal(d["stations"], stations)
                    and np.array_equal(d["periods"], periods), "TM axes")


def surface_job(job):
    """One exact Galerkin solve per period/grid/cover, including a 1-D control.

    The public linearize callback gives the modal E at 10 km, *not* at z=0.
    Reproduce forward_te.solve's analytic continuation through the cover and
    its air boundary condition. The station coordinate is the profile x in
    dE_x/dx in the requested T_zy notation. z is positive down; exp(+iwt).
    """
    it, n, cover = job
    T = periods[it]
    layers = [te.sections(m) for m in models] + [(((), 5.),)]
    interface = []

    def collect(stack, trace, operator, E, gradient, a, gram):
        interface.append(E)
        trace.clear()  # no adjoint needed; free the optional wave-matrix history

    y = te.solve(T, L, n, range(N + 1), cover=cover, rectangles=layers,
                 linearize=collect)
    k, _, phi = te.base.geometry(L, n, 6.)
    iwmu = 2j * np.pi * te.base.MU / T
    p = np.sqrt(k*k + iwmu * 1.e6 / cover)
    e = np.exp(-10*p)
    r = (p-k) / (p+k)
    A = np.stack(interface)
    A[:, 0] -= e[0]
    A *= (1+r)*e / (1+r*e**2)
    A[:, 0] += 1.
    # q=-dE/dz in km^-1. The uniform source contributes only to k=0.
    q = -k * A
    q[:, 0] = p[0]
    scale = np.full(n, np.sqrt(2.))
    scale[0] = 1.
    dphi = -scale*k*np.sin(np.outer(stations, k))
    Ex = A @ phi.T
    Hy = (q @ phi.T) / (1000*iwmu)
    Hz = (A @ dphi.T) / (1000*iwmu)
    tip = Hz / Hy
    # Evaluate x=0 as an extra receiver; it is not in the 12-station design.
    center = (A @ (-scale*k*np.sin(0.*k))) / (q @ scale)
    Z = Ex/Hy
    obs = np.stack((np.log(abs(Z)**2 / abs(iwmu)), np.angle(Z, deg=True)), -1)
    te_err = np.max(abs(obs-y))
    # Independent two-layer admittance (10 km cover over 300 ohm m).
    b = np.sqrt(iwmu * 1.e6 / 300.)
    t = np.tanh(10*p[0])
    z1 = 1000*iwmu*(p[0]+b*t)/(p[0]*(b+p[0]*t))
    one_d_err = np.max(abs(Z[-1]/z1-1))

    # Non-tautological derivative check: sample E around each station and
    # propagate a few metres down from the surface, then differentiate E.
    def at_x(h):
        return A @ (scale*np.cos(np.outer(stations+h, k))).T

    def at_depth(h):
        return (A*np.cosh(p*h) - q*(np.sinh(p*h)/p)) @ phi.T

    h = .002
    dx = (at_x(-2*h)-8*at_x(-h)+8*at_x(h)-at_x(2*h))/(12*h)
    dz = min(.001, .001/abs(p[0]))
    minus_dz = (25*Ex-48*at_depth(dz)+36*at_depth(2*dz)
                -16*at_depth(3*dz)+3*at_depth(4*dz))/(12*dz)
    fd_err = np.max(abs(dx/minus_dz-tip))
    result = dict(tip=tip[:-1], center=center[:-1], one_d=tip[-1],
                  te_error=te_err, one_d_Z_error=one_d_err, fd_error=fd_err,
                  y_te=y[:-1])
    if n == FINE:
        result.update(Ex=Ex[:-1], Hy=Hy[:-1], Hz=Hz[:-1])
    if cover != 100. and it < 9:
        # cover_library.npz contains periods 9..16 only. Solve the first
        # nine as well, instead of replacing them by a constant half-space.
        import forward_tm as tm
        x, z = tm.mesh(1)
        ext = tm.Exterior(x, z, T, cover=cover)
        means, residual, _ = zip(*(ext.response(m, False) for m in models))
        result.update(y_tm=np.array(means), tm_residual=max(residual))
    return result


def forward_signature():
    return hashlib.sha256(inspect.getsource(surface_job).encode()).hexdigest()


def generate(workers):
    check_design()
    fingerprints = manifest()
    configs = [(FINE, 100.), (COARSE, 100.), *((COARSE, u) for u in COVERS)]
    jobs = [(it, n, c) for n, c in configs for it in reversed(range(len(periods)))]
    tic = time.perf_counter()
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for job, fields in zip(jobs, pool.map(surface_job, jobs)):
            results[job] = fields
            if job[0] == 0:
                print("TE modes=%d cover=%g all 17 periods (%.1f s elapsed)"
                      % (job[1], job[2], time.perf_counter()-tic), flush=True)

    def get(key, n=FINE, c=100., ix=range(17), axis=1):
        return np.stack([results[it, n, c][key] for it in ix], axis=axis)

    tip = get("tip")
    with np.load(DATA / "cover_library.npz") as data:
        require(np.array_equal(data["cover"], COVERS), "cover order")
        known = data["y"]
    cover_te = np.stack([get("y_te", COARSE, c) for c in COVERS])
    cover_tm = np.stack([get("y_tm", COARSE, c, range(9)) for c in COVERS])
    cover_tm = np.concatenate((cover_tm, known[:, :, 1]), axis=2)
    archive_err = np.array([
        np.max(abs(get("y_te")-dec.raw("TE"))),
        np.max(abs(get("y_te", COARSE)-dec.raw("TE", "coarse"))),
        np.max(abs(cover_te[:, :, 9:]-known[:, :, 0]))])
    require(np.max(archive_err) < 1.e-8, f"TE archive mismatch {archive_err}")
    require(fingerprints == manifest(), "source data changed during solve")
    extra = {name: np.stack([get(name, n, c, axis=0) for n, c in configs])
             for name in ("one_d", "center", "te_error", "one_d_Z_error", "fd_error")}
    np.savez_compressed(
        ARCHIVE, ids=IDS, periods=periods, stations=stations, core_indices=CORE,
        labels=dec.label, L=L, n=FINE, n_coarse=COARSE, cover=100., Tzy=tip,
        y=np.stack((tip.real, tip.imag), -1), Ex=get("Ex"), Hy=get("Hy"),
        Hz=get("Hz"), Tzy_coarse=get("tip", COARSE), covers=COVERS,
        Tzy_cover=np.stack([get("tip", COARSE, c) for c in COVERS]),
        te_cover=cover_te, tm_cover=cover_tm, archive_error=archive_err,
        diagnostic_grids=np.array(configs), **extra,
        tm_residual=max(d.get("tm_residual", 0.) for d in results.values()),
        input_sha256=json.dumps(fingerprints, sort_keys=True),
        forward_sha256=forward_signature())
    print("Saved", ARCHIVE.name, tip.shape, "peak |Tzy| %.8g" % abs(tip).max(), flush=True)


def reopen_responses():
    check_design()
    with np.load(ARCHIVE, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    require(json.loads(d["input_sha256"].item()) == manifest(), "stale forward inputs")
    require(d["forward_sha256"].item() == forward_signature(), "stale forward code")
    for name, value in (("ids", IDS), ("periods", periods), ("stations", stations),
                        ("core_indices", CORE), ("labels", dec.label), ("covers", COVERS),
                        ("L", L), ("n", FINE), ("n_coarse", COARSE), ("cover", 100.)):
        require(np.array_equal(d[name], value), f"axis {name} changed")
    require(all(np.isfinite(a).all() for a in d.values() if a.dtype.kind in "fci"),
            "nonfinite response")
    require(d["Tzy"].shape == (147, 17, 12) and d["Tzy_cover"].shape == (2, 147, 17, 12),
            "Tzy dimensions")
    require(np.array_equal(d["y"], np.stack((d["Tzy"].real, d["Tzy"].imag), -1)),
            "real/imag storage mismatch")
    return d


def impedance(y, sigma_s):
    """Symmetric inverse square root, algebraically equivalent to decision.whiten.

    ln rho_a has one independent offset per (station, mode) shared over periods.
    After iid scaling the temporal mean has eigenvalue 1+17*(sigma_s/.05)^2.
    Period contrasts, phase and all tipper components are unaffected.
    """
    v = y / np.array([.05, 1.5])
    amp = v[..., 0]
    factor = 1 / np.sqrt(1 + y.shape[1]*(sigma_s/.05)**2)
    amp += (factor-1) * amp.mean(axis=1, keepdims=True)
    return v.reshape(len(y), -1)


def validate(d):
    rows = []

    def check(name, value, limit, grid="all", model="all", **extra):
        passed = bool(value < limit)
        rows.append(dict(test=name, grid=grid, model=model, value=float(value),
                         threshold=float(limit), passed=passed, **extra))
        require(passed, f"{name} {grid} {model}: {value} >= {limit}")

    t = d["Tzy"]
    for j, (n, cover) in enumerate(d["diagnostic_grids"]):
        grid = f"n{n:g}_cover{cover:g}"
        u = (t if n == FINE else d["Tzy_coarse"] if cover == 100.
             else d["Tzy_cover"][COVERS.index(cover)])
        check("layered_1D_max_abs_Tzy", abs(d["one_d"][j]).max(), 1.e-11, grid, "1D")
        check("layered_1D_max_relative_Z_error", d["one_d_Z_error"][j].max(),
              1.e-11, grid, "1D")
        check("antisymmetry_max_abs_sum", abs(u+u[..., ::-1]).max(), 1.e-10, grid)
        check("center_max_abs_Tzy", abs(d["center"][j]).max(), 1.e-10, grid)
        check("TE_Z_vs_solver_max_abs_logrho_or_deg", d["te_error"][j].max(), 1.e-9, grid)
        check("finite_difference_Tzy_max_abs_error", d["fd_error"][j].max(), 1.e-8, grid)
    check("TE_vs_reference_max_abs_logrho_or_deg", d["archive_error"].max(), 1.e-8)
    check("cover_TM_max_relative_residual", float(d["tm_residual"]), 1.e-8, "coarse")
    check("magnetic_ratio_max_abs_error", abs(t-d["Hz"]/d["Hy"]).max(), 1.e-12, "fine")
    Z = d["Ex"]/d["Hy"]
    iwmu = 2j*np.pi*te.base.MU / periods[None, :, None]
    y = np.stack((np.log(abs(Z)**2/abs(iwmu)), np.angle(Z, deg=True)), -1)
    check("saved_fields_vs_te_check", abs(y-dec.raw("TE")).max(), 1.e-8, "fine")
    diff = t-d["Tzy_coarse"]
    for name in (*REP, "all"):
        ii = np.arange(N) if name == "all" else np.flatnonzero(IDS == name)
        err = abs(diff[ii])
        a, b, c = np.unravel_index(err.argmax(), err.shape)
        peak = err[a, b, c]
        check("mesh_max_abs_delta_Tzy", peak, .001 * min(SIGMA_T), "192_vs_384", name,
              peak_id=IDS[ii[a]], period_s=periods[b], station_km=stations[c],
              rms_abs_delta=np.sqrt(np.mean(err**2)), sigma_T_min=min(SIGMA_T),
              max_over_sigma=peak/min(SIGMA_T),
              max_vector_norm_over_sigma=np.linalg.norm(err.reshape(len(ii), -1),
                                                        axis=1).max()/min(SIGMA_T))
    check("mesh_max_full_vector_L2_over_sigma",
          np.linalg.norm(diff.reshape(N, -1), axis=1).max()/min(SIGMA_T),
          .001, "192_vs_384")
    for i, j in ((103, 99), (108, 111), (143, 111)):
        check("mesh_contrast_L2_over_sigma", np.linalg.norm(diff[i]-diff[j])/min(SIGMA_T),
              .001, "192_vs_384", f"{IDS[i]}-{IDS[j]}")
    for mode in ("TE", "TM"):
        for sigma, noise in ((0., "iid"), (.2, "static")):
            x = impedance(dec.raw(mode), sigma)
            r = dec.whiten(mode, noise=noise)
            check("whitening_vs_decision_max_abs_D", abs(cdist(x, x)-cdist(r, r)).max(),
                  1.e-9, "fine_"+mode+"_"+noise)
        sigma = .1
        y = dec.raw(mode)
        C = .05**2*np.eye(len(periods))+sigma**2*np.ones((len(periods), len(periods)))
        amplitudes = y[..., 0].transpose(1, 0, 2).reshape(len(periods), -1)
        white = np.linalg.solve(np.linalg.cholesky(C), amplitudes)
        ref = np.hstack([white.reshape(len(periods), N, -1).transpose(1, 0, 2).reshape(N, -1),
                         y[..., 1].reshape(N, -1)/1.5])
        x = impedance(y, sigma)
        check("whitening_vs_Cholesky_max_abs_D", abs(cdist(x, x)-cdist(ref, ref)).max(),
              1.e-9, "fine_"+mode+"_static_0.1")
    return rows


def write_csv(path, rows):
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    parsed = read_csv(path)
    require(len(parsed) == len(rows), f"reopen {path}")
    for row, saved in zip(rows, parsed):
        require(all(saved[k] == ("" if v is None else str(v)) for k, v in row.items()),
                f"CSV round-trip {path}")


# One negative vs two positives (or vice versa) is a 2-D experiment, even
# when the original whitened observations have 1224 real components.
# Use the audit_core_rule axes, equalizer equations and normal-tail convention.
LIMIT = 10.
PAD = 1.e-11    # numerical allowance, not directed rounding
PHI0 = 1/np.sqrt(2*np.pi)
GH, GH_W = roots_hermitenorm(256)
GH_W *= PHI0
ORDER = 24
GL, GL_W = np.polynomial.legendre.leggauss(ORDER)


def axes(x, i, j, k):
    """i is the singleton, j and k have the other label."""
    v = x[k] - x[j]
    v /= np.linalg.norm(v)
    w = x[j] - x[i]
    w -= (w @ v)*v
    g = np.linalg.norm(w)
    w /= g
    require(abs(w@v) < 1.e-10 and g > 0., "degenerate support")
    return (x-x[i])@w, (x-x[i])@v, g


def quadrature(g, a, b):
    """Composite Gauss-Legendre, with a uniform analytic truncation bound.

    For |Im z| <= r=min(1,1/m,g/m), m=max(|a|,|b|), both exponentials
    in the likelihood sum have arguments within [-1,1] radians. The sum is
    in the right half-plane; |Im log(sum)| <= m*r. The argument of Phi
    therefore has imaginary part <=1. On each radius-r disk the integrand
    phi(z) Phi(...) is analytic and bounded by c exp(1/2)(1+c exp(1/2))<2,
    c=1/sqrt(2*pi). Intervals have half-width <= r/2. By Cauchy's estimate
    the Taylor tail beyond degree 2*ORDER-1 is <=4*2^(-2*ORDER). Both the
    integral and the positive-weight rule have norm equal to interval width.
    Include both omitted normal tails. PAD separately covers roundoff.
    """
    r = min(1., min(1., g)/max(-a, b))
    count = int(np.ceil(2*LIMIT/r))
    h = LIMIT/count
    z = ((2*np.arange(count)[:, None]+1+GL)*h-LIMIT).ravel()
    weights = h*np.tile(GL_W, count)*PHI0*np.exp(-z*z/2)
    bound = 16*LIMIT*2.**(-2*ORDER) + 2*ndtr(-LIMIT)
    return z, weights, bound


def score(y, g, a, b, odds):
    """Choose the two-template label when X + score(Y) >= 0."""
    return np.logaddexp(odds[0]+a*y-a*a/2, odds[1]+b*y-b*b/2)/g - g/2


def three_risks(g, a, b, z, weights):
    y = np.array([0., a, b])[:, None] + z
    t0, t1 = a*y-a*a/2, b*y-b*b/2

    def evaluate(odds):
        val = np.logaddexp(odds[0]+t0, odds[1]+t1)/g
        val[1:] *= -1
        return ndtr(val-g/2)@weights
    return evaluate


def fit_odds(evaluate, start):
    def equations(o):
        e = evaluate(o)
        return e[1:] - e[0]
    fit = root(equations, start, tol=1.e-11)
    return fit.x if np.isfinite(fit.x).all() else start


def triplet(x, inds):
    X, Y, g = axes(x, *inds)
    i, j, k = inds
    a, b = Y[j], Y[k]
    require(a < 0 < b, "endpoint should have been handled as a pair")
    start = np.log(np.array([b, -a])/(b-a))
    # Approximate fit only. All bounds use the independent, bounded rule.
    approx = three_risks(g, a, b, GH, GH_W)
    odds = fit_odds(approx, start)
    z, wt, error = quadrature(g, a, b)
    risk = three_risks(g, a, b, z, wt)
    if np.ptp(risk(odds)) > 5.e-12:
        odds = fit_odds(risk, odds)
    if np.ptp(risk(odds)) > 5.e-10:
        # Some highly skewed mixtures are poorly resolved on Hermite nodes.
        from scipy.optimize import least_squares

        def residual(o):
            u = risk(o)
            return u[1:]-u[0]
        odds = least_squares(residual, start, xtol=1.e-13, gtol=1.e-13,
                             ftol=1.e-13, max_nfev=150).x
    errors = risk(odds)
    prior = softmax([0., *odds])
    bayes = prior @ errors
    # A valid Bayes lower and achieved max-risk upper even if a fit is imperfect.
    return dict(inds=inds, prior=prior, odds=odds, g=g, a=a, b=b, errors=errors,
                bayes=bayes, lower=bayes-error-PAD, upper=errors.max()+error+PAD,
                quad_bound=error, quad_nodes=len(z))


def best_three(x, lab, dist, D, seed=0.):
    """Search both singleton labels. Discard only by risk upper bounds.

    A singleton vs a segment has an attainable linear error Phi(-gap/2).
    If its projection is an endpoint, the closest pair is already optimal.
    A second rule calls the doublet if either one-sided pair test passes.
    With both thresholds d_ij-D/2 from i, misses <= Phi(-D/2) and the
    singleton false-positive probability is bounded by the sum of tails.
    """
    pair = ndtr(-D/2)
    queue = []
    # For a pooled library a known-cover support supplies a lower bound.
    # A competitive pair must have one false-positive tail > target/2 and
    # the other > target-pair. This avoids materializing all O(n^3) triples.
    target = max(pair + PAD, seed - PAD)
    for i in range(len(lab)):
        other = np.flatnonzero(lab != lab[i])
        tail = ndtr(D/2-dist[i, other])
        near = np.flatnonzero(tail > target/2)
        far = np.flatnonzero(tail > target-pair)
        if not len(near) or len(far) < 2:
            continue
        p, q = np.where(tail[near, None]+tail[far] > target)
        j, k = near[p], far[q]
        # De-duplicate, including exact mirror ties; keep canonical ID order.
        keep = (j < k) | ((j > k) & (tail[k] <= target/2))
        j, k = j[keep], k[keep]
        union = tail[j]+tail[k]
        j, k = other[np.minimum(j, k)], other[np.maximum(j, k)]
        u, v, h = dist[i, j], dist[i, k], dist[j, k]
        along = (h*h + (u*u-v*v))/(2*np.maximum(h, 1.e-30))
        gap = np.sqrt(np.maximum(0., u*u-along*along))
        ub = np.minimum(ndtr(-gap/2), union)
        for q in np.flatnonzero((along > 0.) & (along < h) & (ub > target)):
            queue.append((ub[q], (i, j[q], k[q])))
    queue.sort(reverse=True)
    lower, upper, best, tested = pair, target+PAD, None, 0
    for bound, inds in queue:
        if best is not None and bound+PAD <= lower:
            break
        candidate = triplet(x, inds)
        tested += 1
        upper = max(upper, min(bound+PAD, candidate["upper"]))
        if best is None or candidate["lower"] > lower:
            lower = max(lower, candidate["lower"])
            best = candidate
    require(best is not None and best["lower"] > pair, "no improving triplet")
    best.update(search_upper=upper, tested=tested, candidates=len(queue))
    return best


def independent_quad(t):
    """Check all three risks by scalar adaptive integration, not used for fitting."""
    g, a, b, odds = (t[k] for k in ("g", "a", "b", "odds"))
    out = []
    for mx, my, s in ((0., 0., 1.), (g, a, -1.), (g, b, -1.)):
        def f(z):
            return PHI0*np.exp(-z*z/2)*ndtr(s*(mx+score(my+z, g, a, b, odds)))
        out.append(quad(f, -LIMIT, LIMIT, epsabs=3.e-14, epsrel=3.e-13, limit=200)[0])
    return np.max(abs(np.array(out)-t["errors"]))


def grouped_rule(x, subset, lab, dist, t):
    """Extend the triplet classifier to the entire 48-case core as in the audit.

    Group selection errors are bounded by a union of pairwise normal tails.
    No independence between the two stages is assumed.
    """
    rho = np.array([models[i]["rho"] for i in subset])
    i, j, k = t["inds"]
    if not np.all(rho[[i, j, k]] == 9):
        return .5
    across = rho[:, None] != rho[None, :]
    select = np.where(across, ndtr(-dist/2), 0.).sum(axis=1)
    within = np.empty(len(lab))
    for r, offset in ((1, 0), (3, 49)):
        anchor = [list(subset).index(offset+s) for s in (5, 1, 13)]
        X, _, g = axes(x, *anchor)
        mask = rho == r
        within[mask] = ndtr((1-2*lab[mask])*(X[mask]-g/2))
    X, Y, g = axes(x, i, j, k)
    a, b = Y[j], Y[k]
    z, weights, error = quadrature(g, a, b)
    for m in np.flatnonzero(rho == 9):
        s = 1. if lab[m] == lab[i] else -1.
        within[m] = ndtr(s*(X[m]+score(Y[m]+z, g, a, b, t["odds"]))) @ weights
    return min(.5, np.max(within + select + PAD + (rho == 9)*error))


MODES = {"TE": "TE only", "TM": "TM only", "Tipper": "Tipper only",
         "Joint": "TE + TM (Joint)", "Joint+Tipper": "TE + TM + Tipper"}
CASES = {("core", "any"): (CORE, dec.label[CORE]),
         ("core", "basal"): (CORE, (CORE % 49 == 13).astype(int)),
         ("complete", "any"): (dec.idx, dec.label)}
AUG = "Joint+Tipper"
UNKNOWN = "unknown"
CONTROL_COVERS = (80., 100., 120.)


def cover_rule(dist, covers, known):
    """Certify a nearest-template cover selector, allowing a log-score bonus.

    A more difficult cover may need protection against cover selection errors.
    For true m, an alternative n wins with probability Phi(-d/2+(b_n-b_m)/d).
    Bound each conditional error by that cover's achieved risk plus the sum of
    these tails. Minimize the measured bound over one bonus for the hardest
    cover; this is an upper-bound construction, not an assumption on priors.
    """
    risks = {c: item["minimax_upper"] for c, item in known.items()}
    hard = max(risks, key=risks.get)
    base = np.array([risks[c] for c in covers])
    protected = covers == hard
    # Contributions from other templates with the same bonus do not vary.
    across = (covers[:, None] != covers[None, :])
    fixed = across & ~(protected[:, None] | protected[None, :])
    base += np.where(fixed, ndtr(-dist/2), 0.).sum(axis=1)
    D = dist[np.ix_(protected, ~protected)]
    require(D.min() > 0., "ambiguous identical cover templates")

    def evaluate(bonus):
        a = (base[protected]+ndtr(-D/2-bonus/D).sum(axis=1)).max()
        b = (base[~protected]+ndtr(-D/2+bonus/D).sum(axis=0)).max()
        return a, b

    a, b = evaluate(0.)
    best, bonus = min(.5, max(a, b)), 0.
    if b < a and a-min(.5, max(risks.values())) > PAD:
        lo, hi = 0., D.min()**2/2
        for _ in range(36):
            mid = (lo+hi)/2
            u, v = evaluate(mid)
            if max(u, v) < best:
                best, bonus = max(u, v), mid
            if u > v:
                lo = mid
            else:
                hi = mid
    return min(.5, best+PAD), bonus


def bounds(x, dist, lab, members, covers, mode, case, known=None):
    """Minimax lower bounds plus achievable (not generally optimal) upper bounds."""
    neg, pos = (np.flatnonzero(lab == k) for k in (0, 1))
    cross = dist[np.ix_(neg, pos)]
    row, col = np.unravel_index(cross.argmin(), cross.shape)
    i, j = neg[row], pos[col]
    D = dist[i, j]
    pair = ndtr(-D/2)
    w, gap, hi = dec.separator(x[neg], x[pos])
    if np.linalg.norm(w) > 0:
        gap = ((x[pos]@w).min()-(x[neg]@w).max())/np.linalg.norm(w)
    linear = ndtr(-max(0., gap)/2)
    require(gap <= min(hi, D)+1.e-8, "invalid linear margin")

    seed = 0. if known is None else max(r["three_lower"] for r in known.values())
    tri = best_three(x, lab, dist, D, seed)
    qcheck = independent_quad(tri)
    require(qcheck < PAD+tri["quad_bound"], f"independent integral mismatch: {qcheck}")
    ll = max(pair, tri["lower"])
    upper = min(.5, linear+PAD)
    group_upper = selection_upper = bonus = None
    if known is None and case == ("core", "any") and mode in ("Joint", AUG):
        group_upper = grouped_rule(x, members, lab, dist, tri)
        upper = min(upper, group_upper)
    elif known is not None:
        # Unknown physical cover: assign cover by nearest whitened template,
        # then use that cover's rule. The union bound needs no independence.
        selection_upper, bonus = cover_rule(dist, covers, known)
        upper = min(upper, selection_upper)
    require(ll <= upper+PAD and pair <= ll <= .5, "invalid risk bracket")
    tip_dist = (np.linalg.norm(x[i, -408:]-x[j, -408:])
                if mode in (AUG, "Tipper") else 0.)

    def name(r):
        key = IDS[members[r]]
        return key if known is None else f"{key}@{covers[r]:g}"

    result = dict(n=len(np.unique(members)), n_templates=len(lab), n_positive=lab.sum(),
                  n_negative=len(lab)-lab.sum(), open_id=name(i), connected_id=name(j),
                  D=D, lower=pair, pair_lower=pair, pair_D_tipper=tip_dist,
                  margin=gap, hull_hi=hi, linear_upper=linear, grouped_upper=group_upper,
                  cover_selection_upper=selection_upper, cover_bonus=bonus,
                  three_bayes=tri["bayes"],
                  three_lower=tri["lower"], three_upper=tri["upper"],
                  best_three_upper=tri["search_upper"], three_tested=tri["tested"],
                  three_candidates=tri["candidates"], singleton_label=lab[tri["inds"][0]],
                  g=tri["g"], a=tri["a"], b=tri["b"], quad_nodes=tri["quad_nodes"],
                  quad_bound=tri["quad_bound"], quad_difference=qcheck,
                  equalizer_spread=np.ptp(tri["errors"]), minimax_lower=ll,
                  minimax_upper=upper, minimax_gap=upper-ll)
    for key, ii, mass, err in zip("ijk", tri["inds"], tri["prior"], tri["errors"]):
        result["support_"+key] = name(ii)
        result["prior_"+key] = mass
        result["error_"+key] = err
    # Keep the literal audit support for between-channel comparisons even
    # when the strongest three-template lower bound uses different models.
    if case == ("core", "any") and known is None:
        anchor = tuple(list(members).index(n) for n in (103, 99, 111))
        fixed = tri if anchor == tri["inds"] else triplet(x, anchor)
        require(fixed["upper"]-fixed["lower"] < 1.e-8
                and fixed["lower"] <= tri["search_upper"], "fixed audit support")
        result.update(audit_three_bayes=fixed["bayes"], audit_three_lower=fixed["lower"],
                      audit_three_upper=fixed["upper"])
        for code, mass in zip(("M103", "M099", "M111"), fixed["prior"]):
            result["audit_prior_"+code] = mass
    return result


def inputs(d, grid, cover):
    if cover == 100.:
        return (dec.raw("TE", grid), dec.raw("TM", grid),
                d["Tzy"] if grid == "fine" else d["Tzy_coarse"])
    ix = COVERS.index(cover)
    return d["te_cover"][ix], d["tm_cover"][ix], d["Tzy_cover"][ix]


def features(d, grid, cover, sigma_s):
    choices = CONTROL_COVERS if cover == UNKNOWN else (cover,)
    te_y, tm_y, tip = (np.concatenate(parts, axis=0)
                       for parts in zip(*(inputs(d, grid, c) for c in choices)))
    T = np.stack((tip.real, tip.imag), -1).reshape(len(tip), -1)
    TE, TM = impedance(te_y, sigma_s), impedance(tm_y, sigma_s)
    joint = np.hstack((TE, TM))
    yield "TE", None, TE
    yield "TM", None, TM
    yield "Joint", None, joint
    for sigma in SIGMA_T:
        if sigma_s == 0.:
            yield "Tipper", sigma, T/sigma
        yield AUG, sigma, np.hstack((joint, T/sigma))


CONFIGS = [("fine", 100.)]+[("coarse", c) for c in (*CONTROL_COVERS, UNKNOWN)]


def decision_jobs(d):
    for s in SIGMA_S:
        groups = [features(d, grid, cover, s) for grid, cover in CONFIGS[:-1]]
        for batch in zip(*groups):
            mode, t, _ = batch[0]
            require(all((m, v) == (mode, t) for m, v, x in batch), "mode alignment")
            yield s, t, mode, [b[2] for b in batch]


def decision_job(job):
    sigma_s, st, mode, arrays = job
    cache = {}
    for (grid, cover), x in zip(CONFIGS, arrays+[np.vstack(arrays[1:])]):
        choices = CONTROL_COVERS if cover == UNKNOWN else (cover,)
        dist = cdist(x, x)
        for case, (sub, labels) in CASES.items():
            indices = np.concatenate([sub+N*j for j in range(len(choices))])
            members = np.tile(sub, len(choices))
            covers = np.repeat(choices, len(sub))
            lab = np.tile(labels, len(choices))
            known = None
            if cover == UNKNOWN:
                known = {c: cache[grid, c, sigma_s, st, mode, case] for c in choices}
            cache[grid, cover, sigma_s, st, mode, case] = bounds(
                x[indices], dist[np.ix_(indices, indices)], lab, members, covers,
                mode, case, known)
    return cache


def compute_bounds(d, workers=1):
    """Full factorial output. Reuse identical no-Tipper and no-shift statistics."""
    cache = {}
    rows = []
    tic = time.perf_counter()
    if workers == 1:
        for block in map(decision_job, decision_jobs(d)):
            cache.update(block)
    else:
        with ProcessPoolExecutor(max_workers=min(6, workers)) as pool:
            for block in pool.map(decision_job, decision_jobs(d)):
                cache.update(block)
    for grid, cover in CONFIGS:
        for sigma_s in SIGMA_S:
            for st in SIGMA_T:
                for case in CASES:
                    joint = cache[grid, cover, sigma_s, None, "Joint", case]
                    both = cache[grid, cover, sigma_s, st, AUG, case]
                    for mode, description in MODES.items():
                        s = 0. if mode == "Tipper" else sigma_s
                        t = st if mode in (AUG, "Tipper") else None
                        r = cache[grid, cover, s, t, mode, case]
                        record = dict(grid=grid, cover_ohm_m=cover,
                                      noise="iid" if sigma_s == 0. else "static",
                                      sigma_s=sigma_s, sigma_T=st, cut=len(periods),
                                      library=case[0], target=case[1], mode=mode,
                                      observables=description, **r)
                        if mode == AUG:
                            # Differences of lower bounds are not, in general, risk gains.
                            record.update(
                                pair_gain_pp=100*(joint["pair_lower"]-both["pair_lower"]),
                                three_gain_pp=100*(joint["three_bayes"]-both["three_bayes"]),
                                minimax_gain_lower_pp=100*max(
                                    0., joint["minimax_lower"]-both["minimax_upper"]),
                                minimax_gain_upper_pp=100*max(
                                    0., joint["minimax_upper"]-both["minimax_lower"]))
                        rows.append(record)
    print("Bounds:", len(rows), "rows, %.1f s" % (time.perf_counter()-tic), flush=True)
    return rows


def index_rows(rows):
    return {(r["grid"], r["cover_ohm_m"], r["library"], r["target"],
             r["sigma_s"], r["sigma_T"], r["mode"]): r for r in rows}


def midpoint_replay(rows, tip):
    """Independent replay of the project's 200,000-midpoint core calculation."""
    import audit_core_rule as audit
    i, j, k = [list(IDS).index(name) for name in audit.SUPPORT]
    width = 2*audit.LIMIT/audit.N
    z = (np.arange(audit.N)+.5)*width-audit.LIMIT
    weights = width*PHI0*np.exp(-z*z/2)
    largest, spread, count = 0., 0., 0
    for r in rows:
        if not (r["grid"] == "fine" and r["library"] == "core" and r["target"] == "any"
                and (r["mode"] == AUG or (r["mode"] == "Joint" and r["sigma_T"] == .02))):
            continue
        C = np.eye(len(periods))*.05**2+r["sigma_s"]**2
        chol = np.linalg.cholesky(C)
        features = []
        for mode in ("TE", "TM"):
            obs = dec.raw(mode)
            q = obs[..., 0].transpose(1, 0, 2).reshape(len(periods), -1)
            white = np.linalg.solve(chol, q).reshape(len(periods), N, -1)
            features.extend([white.transpose(1, 0, 2).reshape(N, -1),
                             obs[..., 1].reshape(N, -1)/1.5])
        if r["mode"] == AUG:
            features.extend([part.reshape(N, -1)/r["sigma_T"] for part in (tip.real, tip.imag)])
        X, Y, g = audit.basis(np.hstack(features), i, j, k)
        u, v = Y[j], Y[k]
        prior = np.array([r["audit_prior_"+name] for name in audit.SUPPORT])
        odds = np.log(prior[1:]/prior[0])
        risks = []
        for m in (i, j, k):
            h = g/2-np.logaddexp(odds[0]+u*(Y[m]+z)-u*u/2,
                                 odds[1]+v*(Y[m]+z)-v*v/2)/g
            risks.append(ndtr((1-2*dec.label[m])*(X[m]-h))@weights)
        largest = max(largest, abs(prior@risks-r["three_bayes"]))
        spread = max(spread, np.ptp(risks))
        count += 1
    require(count == len(SIGMA_S)*(1+len(SIGMA_T)), "incomplete midpoint replay")
    return largest, spread


def audit_tables(rows, validation):
    idx = index_rows(rows)
    required = 5 * len(CASES) * len(SIGMA_S) * len(SIGMA_T) * len(MODES)
    require(len(idx) == len(rows) == required, "incomplete or duplicate factorial")

    def check(name, value, tol):
        validation.append(dict(test=name, grid="bounds", model="all",
                               value=float(value), threshold=tol, passed=bool(value < tol)))
        require(value < tol, f"{name}: {value}")

    # Direct replication of the archived decision and basal benchmarks.
    comparison = []
    for ref in read_csv(DATA / "bounds.csv"):
        if (ref["library"] not in ("core", "complete") or ref["cut"] != "17"
                or ref["noise"] not in ("iid", "static")):
            continue
        sig = 0. if ref["noise"] == "iid" else .2
        r = idx[ref["grid"], 100., ref["library"], "any", sig, .02, ref["mode"]]
        require((r["open_id"], r["connected_id"]) ==
                (ref["open_id"], ref["connected_id"]), "decision pair ID mismatch")
        comparison.extend(abs(r[k]-float(ref[k])) for k in ("D", "lower"))
    for ref in read_csv(DATA / "controls.csv"):
        if ref["target"] == "basal":
            r = idx["fine", 100., "core", "basal", 0., .02, ref["mode"]]
            comparison.extend(abs(r[k]-float(ref[k])) for k in ("D", "lower"))
    check("decision_and_controls_max_abs_D_or_risk", max(comparison), 1.e-10)
    audit = []
    for ref in read_csv(DATA / "audit_core_rule.csv"):
        r = idx[ref["grid"], 100., "core", "any", 0., .02, "Joint"]
        require(float(ref["lower"]) <= r["minimax_lower"] <= r["minimax_upper"]
                <= float(ref["upper"]), "core bracket inconsistent with audit")
        audit.append(abs(r["three_bayes"]-float(ref["bayes"])))
        for k in "ijk":
            audit.append(abs(r["prior_"+k]-float(ref["prior_"+r["support_"+k]])))
    check("audit_core_rule_max_abs_bayes_or_prior", max(audit), 1.e-10)
    with np.load(ARCHIVE, allow_pickle=False) as f:
        replay, spread = midpoint_replay(rows, f["Tzy"])
    check("audit_200k_midpoint_max_abs_bayes_delta", replay, 1.e-10)
    check("audit_200k_midpoint_max_support_risk_spread", spread, 1.e-10)
    check("three_point_independent_quad_max_difference",
          max(r["quad_difference"] for r in rows), 2.e-11)
    check("three_point_max_risk_spread", max(r["equalizer_spread"] for r in rows), 1.e-8)
    check("best_three_point_max_bracket",
          max(r["best_three_upper"]-r["three_lower"] for r in rows), 1.e-8)
    check("fixed_cover_core_joint_max_minimax_bracket",
          max(r["minimax_gap"] for r in rows if r["library"] == "core" and
              r["target"] == "any" and r["mode"] in ("Joint", AUG)
              and r["cover_ohm_m"] != UNKNOWN), 1.e-8)
    check("unknown_cover_core_joint_max_minimax_bracket",
          max(r["minimax_gap"] for r in rows if r["library"] == "core" and
              r["target"] == "any" and r["mode"] in ("Joint", AUG)
              and r["cover_ohm_m"] == UNKNOWN), 1.e-8)
    invariant, monotone, nuisance = [], [], []
    for key, row in idx.items():
        grid, c, lib, target, s, t, m = key
        prefix = grid, c, lib, target
        if m == "Tipper":
            base = idx[prefix+(0., t, m)]
            invariant.extend(abs(row[k]-base[k]) for k in ("D", "three_bayes"))
        for field in ("pair_lower", "three_bayes"):
            v = row[field]
            if m == AUG:
                monotone.append(v - idx[prefix+(s, t, "Joint")][field])
            if m in (AUG, "Tipper"):
                monotone.append(idx[prefix+(s, min(SIGMA_T), m)][field] - v)
            for lower_s in SIGMA_S:
                if lower_s < s:
                    monotone.append(idx[prefix+(lower_s, t, m)][field] - v)
            if c == UNKNOWN:
                nuisance.append(max(idx[grid, cc, lib, target, s, t, m][field]
                                    for cc in CONTROL_COVERS) - v)
    check("static_shift_tipper_invariance", max(invariant), 1.e-14)
    check("max_information_monotonicity_violation", max(0., max(monotone)), 1.e-9)
    check("max_unknown_cover_nesting_violation", max(0., max(nuisance)), 1.e-9)


def comparison(index, grid, cover, case, s, t):
    key = (grid, cover, *case, s, t)
    base, aug = (index[key+(m,)] for m in ("Joint", AUG))
    out = dict(grid=grid, cover_ohm_m=cover, library=case[0], target=case[1],
               sigma_s=s, sigma_T=t)
    for label, r in (("joint", base), ("joint_tipper", aug)):
        out[label] = dict(pair=[r["open_id"], r["connected_id"]], D=r["D"],
                          pair_lower=r["pair_lower"],
                          support=[r["support_"+k] for k in "ijk"],
                          three_bayes=r["three_bayes"], three_lower=r["three_lower"],
                          minimax_interval=[r["minimax_lower"], r["minimax_upper"]])
    out.update(pair_gain_pp=aug["pair_gain_pp"], three_gain_pp=aug["three_gain_pp"],
               minimax_gain_interval_pp=[aug["minimax_gain_lower_pp"],
                                         aug["minimax_gain_upper_pp"]])
    if case == ("core", "any"):
        ref = index[(grid, cover, *case, 0., t, "Joint")]
        no_shift = index[(grid, cover, *case, 0., t, AUG)]
        penalty = 100*(base["three_bayes"]-ref["three_bayes"])
        out.update(shift_penalty_joint_pp=penalty,
                   additional_gain_vs_unshifted_pp=aug["three_gain_pp"]-no_shift["three_gain_pp"],
                   gain_as_percent_of_shift_penalty=(
                       100*aug["three_gain_pp"]/penalty if penalty > 1.e-8 else None))
    return out


def summarize(d, rows, validation):
    index = index_rows(rows)
    peak = np.unravel_index(abs(d["Tzy"]).argmax(), d["Tzy"].shape)
    ig, it, ix = peak
    fine = [comparison(index, "fine", 100., case, s, t)
            for case in CASES for s in SIGMA_S for t in SIGMA_T]
    cover = [comparison(index, "coarse", c, ("core", "any"), s, .02)
             for c in (*CONTROL_COVERS, UNKNOWN) for s in SIGMA_S]
    reference = {}
    for key, description in MODES.items():
        r = index["fine", 100., "core", "any", 0., .02, key]
        reference[description] = {k: r[k] for k in ("D", "pair_lower", "three_bayes",
                                                   "minimax_lower", "minimax_upper")}
    maxima = {k: max(row["value"] for row in validation if row["test"] == k)
              for k in dict.fromkeys(v["test"] for v in validation)}
    paired = [r for r in rows if r["library"] == "core" and r["target"] == "any"
              and r["mode"] in ("Joint", AUG)]
    extra = ("decision.py", "audit_core_rule.py", "controls.py", "data/bounds.csv",
             "data/controls.csv", "data/audit_core_rule.csv")
    return dict(
        schema="tipper-1", bounds_rows=len(rows), validation_rows=len(validation),
        data_dictionary=dict(
            reference="17 periods; fine TE (te_check) and TM (tm_fine); cover 100 ohm m.",
            dimensions="Tzy, Ex, Hy, Hz: [model, period, station]; y adds [Re, Im].",
            transfer="exp(+i omega t), z down. Hy=-d_z Ex/(i omega mu0); "
                     "Hz=d_x Ex/(i omega mu0); Tzy=Hz/Hy. Derivatives km^-1 converted to m^-1.",
            fields="Unit electric incident amplitude as in forward_te; Tzy dimensionless. "
                   "x denotes profile position in the stated transfer convention.",
            solver="Cosine Galerkin TE on [0,96] km with analytic cover and air condition; "
                   "192/384 modes. TM uses the project's finite-volume grid.",
            cover_archive="Tzy_cover, te_cover, tm_cover prepend [80,120] ohm m on "
                          "the coarse grid. TM periods 0:9 were solved; 9:17 use cover_library.npz.",
            diagnostic_grids="Rows [modes,cover]; center [grid,period,model]; "
                             "one_d [grid,period,station]. Center is not a decision datum.",
            cases={"core/any": "48 open/main models, strict g=0 bridge at any depth.",
                   "core/basal": "48 models; only M013, M062, M111 are positive (controls.py).",
                   "complete/any": "147 models including core and 36 weak seams; positive iff g=0."},
            noise="Independent Gaussian sigma_ln_rho=0.05, sigma_phase_deg=1.5. "
                  "One N(0,sigma_s^2) additive ln-rho offset per station and mode, shared "
                  "over all periods; integrated out analytically. Independent sigma_T per "
                  "real and imaginary magnetic component. No static shift in phase or Tzy.",
            cover="80,100,120 ohm m are physical uniform covers, not electric shifts. "
                  "Fixed-cover bounds condition on that value. Unknown pools all three "
                  "as finite nuisance templates; names append @cover. Compare coarse to coarse.",
            stations_km=stations.tolist(), periods_s=periods.tolist(),
            sigma_T=list(SIGMA_T), sigma_s=list(SIGMA_S),
            rows="One row per grid/cover, target, sigma_s, sigma_T, mode. "
                 "No-Tipper rows repeat over sigma_T; Tipper-only rows repeat over sigma_s.",
            decision="D: minimum opposite-label Mahalanobis distance. lower=pair_lower"
                     "=Phi(-D/2). open_id/connected_id denote negative/positive for the target. "
                     "i is the singleton opposite j,k. best_three_upper bounds the maximum "
                     "three-template minimax error, not the full-library risk. audit_three_* "
                     "uses the fixed M103/M099/M111 support on each fixed-cover core/any row.",
            minimax="Minimax interval = max(pair, Bayes lower) to the best achieved upper "
                    "from a linear separator, resistivity-group rule, or cover assignment. "
                    "Only tight intervals identify the full-library risk numerically. "
                    "A positive cover_bonus protects the cover with the largest conditional "
                    "upper in the nearest-template log score.",
            units="Risks are probabilities. Gain = Joint minus Joint+Tipper, in percentage "
                  "points (pp). Pair/three gains compare the corresponding subproblems; "
                  "only minimax_gain_interval_pp brackets the full-risk gain.",
            quadrature="256-node Hermite initialization, bounded composite Gauss-Legendre "
                       "risk integration plus independent adaptive quadrature. All 12 fine "
                       "core joint conditions also use a 200,000-midpoint audit replay. Prior fitting "
                       "does not replace risk integration. Error allowance is not directed rounding."),
        headline_core_any_sigma_T_002=reference,
        fine_joint_comparisons=fine, coarse_core_cover_comparisons_sigma_T_002=cover,
        checks=dict(all_passed=all(v["passed"] for v in validation), maxima=maxima,
                    peak_abs_Tzy=abs(d["Tzy"][peak]), peak_model=IDS[ig],
                    peak_period_s=periods[it], peak_station_km=stations[ix],
                    max_mesh_delta_over_sigma_min=maxima["mesh_max_abs_delta_Tzy"]/min(SIGMA_T),
                    max_fixed_core_joint_width=max(r["minimax_gap"] for r in paired
                                                   if r["cover_ohm_m"] != UNKNOWN),
                    max_unknown_cover_core_joint_width=max(r["minimax_gap"] for r in paired
                                                           if r["cover_ohm_m"] == UNKNOWN),
                    integration_limit=LIMIT, legendre_order=ORDER, roundoff_pad=PAD),
        provenance=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                        env=PINS, input_sha256={**manifest(), **{k: sha(ROOT/k) for k in extra}},
                        sha256={p.name: sha(p) for p in (Path(__file__), ARCHIVE, VALIDATION, BOUNDS)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(len(periods), os.cpu_count() or 1),
                        help="independent single-thread period solves; bounds use at most six")
    parser.add_argument("--reuse", action="store_true", help="use verified magnetic archive")
    args = parser.parse_args()
    require(args.workers > 0, "positive workers required")
    if not args.reuse:
        generate(args.workers)
    d = reopen_responses()
    validation = validate(d)
    rows = compute_bounds(d, args.workers)
    audit_tables(rows, validation)
    write_csv(VALIDATION, validation)
    write_csv(BOUNDS, rows)
    summary = summarize(d, rows, validation)
    with SUMMARY.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2, allow_nan=False, default=lambda v: v.item())
        f.write("\n")
    saved = json.loads(SUMMARY.read_text(encoding="utf-8"))
    require(saved["checks"]["all_passed"] and saved["bounds_rows"] == len(read_csv(BOUNDS))
            and saved["validation_rows"] == len(read_csv(VALIDATION)), "summary round trip")
    require(sha(ARCHIVE) == saved["provenance"]["sha256"][ARCHIVE.name], "archive changed")
    print(f"Passed {len(validation)} checks; max |Tzy|={saved['checks']['peak_abs_Tzy']:.9g}")
    for r in saved["fine_joint_comparisons"]:
        if r["sigma_T"] == .02:
            print(r["library"], r["target"], "sigma_s", r["sigma_s"],
                  "three-point %.9f -> %.9f; pair %.9f -> %.9f" % (
                      r["joint"]["three_bayes"], r["joint_tipper"]["three_bayes"],
                      r["joint"]["pair_lower"], r["joint_tipper"]["pair_lower"]))


if __name__ == "__main__":
    main()
