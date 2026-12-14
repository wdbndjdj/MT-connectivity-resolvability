"""Paired, direct 2-D TE+TM image tests for M143 and M111.

Build when the three outputs are absent: python -B inversion_ensemble.py --workers 17
If all three data products exist, the same command performs a read-only audit.
For a full physical replay and independent seed-18 cold-start certificate:
python -B inversion_ensemble.py --replay-all --refit-seed18

The paired seeds 18..37 extend smooth_sensitivity.extra. Only the noise is
resampled; these are not 40 independent geological examples. For seed 18
we replay the two archived smooth fits through the actual forward operator.
Thereafter both cases start from the SAME mean log image of the two fits,
never a case-specific warm start. Neither truth nor screening enters a fit.

Free L2 uses the published discrepancy step and stopping test. L1 uses a
smoothed absolute penalty and the same discrepancy step, with an inner
IRLS loop at fixed linearization. The lock is a nonlinear L2 refit with
the free fit's final alpha held fixed: retuning both to the same WRMS would
largely erase the measured contrast by construction. This is a regularized
sensitivity test, NOT a chi-square reference-law test. Higher deltas predict
bridge. Threshold errors are descriptive (optimized in these same 40 rows).
Deltas contain data residuals only, not regularization; either may be negative.
Above-target fits with three successive WRMS changes below 5e-5 are retained
and flagged. Locked fits instead stop on joint stability of the fixed-alpha
objective and WRMS; they may continue past an initial 55-step block.
Rates use all 20 draws per case, including any abstentions.
"""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMBA_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["SOURCE_DATE_EPOCH"] = "0"

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import time

import numpy as np
from scipy.linalg import solve

from smooth_inversion_compare import (CASES, DATA, DAMP, HOST, NAMES, SEED,
                                      TARGET, TOL, bottleneck, choose_step,
                                      inputs, rms)
from smooth_operators import (P, SCALE, SHAPE, X, Z, forward, periods, roughness,
                              stations)
from robust import Selective

KEYS = CASES[:2]
SEEDS = tuple(range(SEED, SEED + 20))
D = roughness()
Q2 = D.T @ D
EPS = 0.05
LOW, HIGH = np.log([0.05, 5000.])
# Edges coincide exactly with the gap boundaries. These are half-mesh cells.
GAP = ((X[1:] <= 1.) & (Z[:-1, None] >= 10.) & (Z[1:, None] <= 15.)).ravel()
GAP_LOW = np.where(GAP, np.log(100.), LOW)
DRAWS = DATA / "inversion_ensemble_20seeds.csv"
SUMMARY = DATA / "inversion_ensemble_summary.csv"
DEMO = DATA / "inversion_l1_constrained_demo.npz"


@dataclass
class Fit:
    m: np.ndarray
    y: np.ndarray
    r: np.ndarray
    J: np.ndarray
    wrms: float
    chi2: float
    steps: int = 0
    alpha: float = 0.
    stop: str = ""


def evaluate(m, obs, cover, pool):
    """Exact physical prediction and adjoint; all 816 standardized residuals."""
    y, jac = forward(m, cover, pool, jacobian=True)
    r = ((y - obs) / SCALE).ravel()
    J = (jac / SCALE[None, None, None, :, None]).reshape(-1, P)
    chi2 = float(r @ r)
    if r.size != 816 or not np.isfinite(chi2) or not np.isfinite(J).all():
        raise ArithmeticError("Invalid joint residual or sensitivity")
    return Fit(m, y, r, J, rms(r), chi2)


def penalty(m, sharp):
    v = D @ (m - HOST)
    if sharp:
        return float(2. * np.sum(np.hypot(v, EPS) - EPS))
    return float(v @ v)


def occam_step(f, sharp, tau):
    """Reweight the same edge/contact rows, not the observation residuals."""
    if not sharp:
        return choose_step(f.J, f.r, f.m, Q2, tau, TARGET)
    # Several cheap linear subproblems per costly new nonlinear Jacobian.
    x = f.m
    for _ in range(4):
        weights = 1. / np.hypot(D @ (x - HOST), EPS)
        q = D.T @ (weights[:, None] * D)
        dm, alpha, _ = choose_step(f.J, f.r, f.m, q, tau, TARGET)
        if np.max(np.abs(f.m + dm - x)) < .005:
            break
        x = f.m + dm
    v = D @ (f.m - HOST)
    slope = (f.J.T @ f.r + alpha * (D.T @ (v / np.hypot(v, EPS)))) @ dm
    return dm, alpha, slope


def box_step(H, g, lo, hi):
    """Primal active-set solution of min 0.5 d'Hd + g'd with lo<=d<=hi.

    Start feasible, clamp crossing coordinates and release any active bounds
    with the wrong multiplier sign. Handles the gap and physical bounds alike.
    """
    x = np.zeros_like(g)
    fixed = ((lo == 0.) & (g >= 0.)) | ((hi == 0.) & (g <= 0.))
    for _ in range(4 * len(x)):
        free = ~fixed
        b = -g[free] - H[np.ix_(free, fixed)] @ x[fixed]
        y = x.copy()
        if free.any():
            y[free] = solve(H[np.ix_(free, free)], b, assume_a="pos",
                            check_finite=False)
        bad = (y < lo) | (y > hi)
        if bad.any():
            ratios = (np.clip(y, lo, hi)[bad] - x[bad]) / (y[bad] - x[bad])
            step = max(0., ratios.min())
            x = np.clip(x + step * (y - x), lo, hi)
            hit = np.flatnonzero(bad)[np.argmin(ratios)]
            x[hit] = lo[hit] if y[hit] < lo[hit] else hi[hit]
            fixed[hit] = True
            continue
        x = y
        grad = H @ x + g
        wrong = fixed & (((x == lo) & (grad < -1.e-9)) |
                         ((x == hi) & (grad > 1.e-9)))
        if not wrong.any():
            return x
        fixed[wrong] = False
    raise RuntimeError("Bounded normal equations did not converge")


def fit_image(obs, cover, pool, start, *, sharp=False, lock_alpha=None,
              verbose=False):
    """Occam free fit, IRLS fit, or fixed-alpha gap-bounded nonlinear refit."""
    locked = lock_alpha is not None
    lower = GAP_LOW if locked else np.full(P, LOW)
    if isinstance(start, Fit) and not locked:
        # The first IRLS linearization is *exactly* the last free L2 one.
        f = Fit(start.m, start.y, start.r, start.J, start.wrms, start.chi2)
    else:
        f = evaluate(np.clip(start, lower, HIGH), obs, cover, pool)
    tau = DAMP
    # A few noise realizations can have a discrepancy floor above the target.
    # Retain their observed fits and status rather than screening out seeds.
    tiny = 0
    for n in range(1, 56):
        old = penalty(f.m, sharp)
        for _ in range(6):
            if locked:
                alpha = lock_alpha
                g = f.J.T @ f.r + alpha * (Q2 @ (f.m - HOST))
                H = f.J.T @ f.J + alpha * Q2 + tau * np.eye(P)
                dm = box_step(H, g, lower - f.m, HIGH - f.m)
                slope = g @ dm
            else:
                dm, alpha, slope = occam_step(f, sharp, tau)
            fraction = min(1., 1.5 / max(np.max(abs(dm)), 1.e-12))
            obj = f.chi2 + alpha * old
            accepted = False
            for _ in range(7):
                trial = f.m + fraction * dm
                if locked:
                    trial = np.clip(trial, lower, HIGH)
                if trial.min() >= LOW and trial.max() <= HIGH and slope < 0.:
                    nxt = evaluate(trial, obs, cover, pool)
                    new = penalty(trial, sharp)
                    if nxt.chi2 + alpha * new <= obj + 2.e-4 * fraction * slope:
                        accepted = True
                        break
                fraction *= .5
            if accepted:
                break
            tau *= 10.
        if not accepted:
            if not f.steps:
                raise RuntimeError("No initial descent step")
            f.stop = "stalled"
            return f
        nxt.steps, nxt.alpha = n, float(alpha)
        if verbose:
            print(n, round(nxt.wrms, 7), round(new, 5), round(alpha, 6),
                  round(fraction, 5), round(tau, 4), flush=True)
        diff = abs(nxt.wrms - f.wrms)
        if locked:
            improvement = obj - (nxt.chi2 + alpha * new)
            if diff < 5.e-5 and improvement <= 1.e-5 * obj:
                nxt.stop = "fixed_alpha"
                return nxt
        else:
            stable = (abs(new - old) <= .01 * new if sharp else
                      abs(np.sqrt(new) - np.sqrt(old)) <= .01 * np.sqrt(new))
            if stable and max(abs(f.wrms - TARGET), abs(nxt.wrms - TARGET)) <= TOL:
                nxt.stop = "discrepancy"
                return nxt
            tiny = tiny + 1 if diff < 5.e-5 and nxt.wrms > TARGET + TOL else 0
            if tiny >= 3:
                nxt.stop = "above_target_plateau"
                return nxt
        f = nxt
        tau = max(DAMP, tau / 2.)
    f.stop = "iteration_limit"
    return f


def fit_locked(obs, cover, pool, start, alpha, *, completed=0):
    """Continue weakly damped locks to convergence, never retuning alpha.

    At a block boundary refresh the Jacobian and reset the increment
    damping, NOT the resistivity model. The result must pass both tests.
    """
    while completed < 220:
        fit = fit_image(obs, cover, pool, start, lock_alpha=alpha)
        completed += fit.steps
        if fit.stop == "fixed_alpha":
            fit.steps = completed
            return fit
        if fit.stop != "iteration_limit":
            raise RuntimeError(f"Locked refit stopped early: {fit.stop}")
        start = fit.m
    raise RuntimeError(f"Locked refit did not converge after {completed} steps")


def archive(key, obs, cover, pool):
    """Seed-18 replay; obtain alpha from the last *accepted* smooth step."""
    with np.load(DATA / f"smooth_{key}.npz", allow_pickle=False) as a:
        np.testing.assert_array_equal(a["observation"], obs)
        np.testing.assert_array_equal(a["x_edges"], X)
        np.testing.assert_array_equal(a["z_edges"], Z)
        np.testing.assert_equal(float(a["cover"]), cover)
        f = evaluate(a["log_rho"], obs, cover, pool)
        np.testing.assert_allclose(f.y, a["predicted"], atol=2.e-7, rtol=0.)
        f.steps = int(a["steps"])
    hist = read_csv(DATA / f"smooth_{key}_history.csv")
    f.alpha = float(hist[-2]["alpha_next"])
    f.stop = "published_replay"
    ref = next(r for r in read_csv(DATA / "smooth_summary.csv") if r["case"] == key)
    path = bottleneck(f.m)[0]
    assert f.steps == int(ref["steps"]) == len(hist) - 1
    np.testing.assert_allclose([f.wrms, path], [float(ref["wrms"]), float(ref["path_rho"])],
                               rtol=0., atol=2.e-8)
    assert NAMES[int(path < 10.)] == ref["image"]
    return f


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def common_start():
    images = []
    for key in KEYS:
        with np.load(DATA / f"smooth_{key}.npz", allow_pickle=False) as a:
            images.append(a["log_rho"])
    return np.mean(images, axis=0)


def jacobian_errors(pool):
    """Reproduce check_jacobian's random and seam directions without its CSV write."""
    rng = np.random.default_rng(51879)
    point = np.log(5.) + rng.uniform(0., 3., P)
    terms = [10, 12, 14, 16]
    _, J = forward(point, 91., pool, jacobian=True, indices=terms)
    seam = np.zeros(SHAPE)
    seam[(Z[:-1] >= 14.) & (Z[:-1] < 15.), 0] = 1.
    h = .002
    errors = []
    for v in (rng.uniform(-1., 1., P), seam.ravel()):
        plus, minus = (forward(point + sign * h * v, 91., pool, indices=terms)[0]
                       for sign in (1, -1))
        fd = (plus - minus) / (2 * h) / SCALE
        adj = (J @ v) / SCALE
        errors.append([np.linalg.norm(a - b) / np.linalg.norm(a)
                       for a, b in zip(fd, adj)])
    errors = np.array(errors)
    if not np.all(errors < 5.e-4):
        raise ArithmeticError(f"Adjoint check failed: {errors}")
    return errors


def screen(obs, rule):
    prediction, flags = rule.predict(obs)
    reason = ("residual" if flags["far"][0] else "mixed" if flags["mixed"][0]
              else "empty" if flags["empty"][0] else "unanimous")
    return NAMES[int(prediction[0])], reason


def truth_path(meta):
    # In these two trim geometries the basal strip either spans the wings
    # or contains a narrow seam. No truth information is passed to a solver.
    if (meta["style"], meta["z"], meta["h"]) != ("trim", 14., 1.):
        raise ValueError("Unexpected geometry")
    return max(meta["rho"], meta["seam"]) if meta["g"] else meta["rho"]


def describe(f, obs, name):
    path, centre = bottleneck(f.m)
    residual = (f.y - obs) / SCALE
    te, tm = rms(residual[0]), rms(residual[1])
    np.testing.assert_allclose([f.wrms ** 2, f.chi2],
                               [(te ** 2 + tm ** 2) / 2., np.sum(residual ** 2)],
                               rtol=1.e-13)
    data = dict(steps=f.steps, stop=f.stop, alpha=f.alpha, wrms=f.wrms,
                wrms_te=te, wrms_tm=tm, chi2=f.chi2, path_rho=path,
                min_centre=centre, call=NAMES[int(path < 10.)],
                roughness=np.sqrt(penalty(f.m, False)))
    if name != "locked":
        data["within_tol"] = int(abs(f.wrms - TARGET) <= TOL)
    return {f"{name}_{k}": v for k, v in data.items()}


def run_case(seed, key, mean, obs, meta, start, locked_start, rule, pool):
    cover = float(np.exp(obs[:, :9, :, 0].mean()))
    if seed == SEED:
        free = archive(key, obs, cover, pool)
    else:
        free = fit_image(obs, cover, pool, start)
    sharp = fit_image(obs, cover, pool, free, sharp=True)
    locked = fit_locked(obs, cover, pool, free.m if locked_start is None else locked_start,
                        free.alpha)
    pred, reason = screen(obs, rule)
    truth = truth_path(meta)
    assert meta["id"] == key and (truth < 10.) == bool(meta["label"])
    result = dict(case=key, truth=NAMES[int(meta["label"])], true_path_rho=truth,
                  noise_seed=seed, noise_wrms=rms((obs - mean) / SCALE),
                  fit_cover=cover, n_data=obs.size, target_wrms=TARGET, epsilon=EPS)
    fits = dict(l2=free, l1=sharp, locked=locked)
    for name, fit in fits.items():
        result.update(describe(fit, obs, name))
    gap_rho = np.exp(locked.m[GAP])
    assert gap_rho.size == 40 and gap_rho.min() >= 100. - 1.e-10
    assert locked.alpha == free.alpha and result["locked_call"] == "open"
    result.update(locked_gap_min=gap_rho.min(), locked_n_active=int(sum(gap_rho <= 100. + 1.e-8)),
                  delta_wrms=locked.wrms - free.wrms, delta_chi2=locked.chi2 - free.chi2,
                  screened147=pred, reason=reason)
    return result, fits


def discrimination(open_scores, bridge_scores):
    """Exact empirical AUC, exhaustive one-cut error, empirical range overlap.

    Scores strictly above a cut are called bridge. Ties receive half credit
    for AUC and are never split by a cut. Among equal-error cuts prefer the
    most balanced error counts, then the lower cut. Overlap is the intersection
    of the two closed min/max ranges; count actual points in it from each class.
    """
    o, b = np.array(open_scores), np.array(bridge_scores)
    if not (len(o) == len(b) and np.isfinite(np.r_[o, b]).all()):
        raise ValueError("Expected complete paired scores")
    diff = b[:, None] - o
    wins = int((diff > 0).sum())
    ties = int((diff == 0).sum())
    auc = (wins + .5 * ties) / diff.size
    levels = np.unique(np.r_[o, b])
    cuts = np.r_[np.nextafter(levels[0], -np.inf), levels]
    fp, fn = (o[:, None] > cuts).sum(0), (b[:, None] <= cuts).sum(0)
    k = np.lexsort((cuts, abs(fp - fn), fp + fn))[0]
    low, high = max(o.min(), b.min()), min(o.max(), b.max())
    in_o = int(((o >= low) & (o <= high)).sum())
    in_b = int(((b >= low) & (b <= high)).sum())
    return dict(auc=auc, wins=wins, ties=ties, comparisons=diff.size,
                best_cut_gt=cuts[k], best_fp=int(fp[k]), best_fn=int(fn[k]),
                best_errors=int(fp[k] + fn[k]),
                best_error_rate=float((fp[k] + fn[k]) / (len(o) + len(b))),
                overlap_low=low if low <= high else "",
                overlap_high=high if low <= high else "",
                overlap_open=in_o, overlap_bridge=in_b,
                overlap_fraction=(in_o + in_b) / (len(o) + len(b)),
                paired_bridge_higher=int((b > o).sum()))


def summarize(records):
    """One row per case, with identical pooled pair statistics on both rows."""
    by_key = {key: sorted((r for r in records if r["case"] == key),
                          key=lambda r: int(r["noise_seed"])) for key in KEYS}
    pooled = {}
    for score in ("delta_wrms", "delta_chi2"):
        scores = [[float(r[score]) for r in by_key[k]] for k in KEYS]
        stats = discrimination(*scores)
        pooled.update({f"{score}_{k}": v for k, v in stats.items()})
    out = []
    for key, group in by_key.items():
        assert [int(r["noise_seed"]) for r in group] == list(SEEDS)
        n = len(group)
        truth = group[0]["truth"]
        row = dict(case=key, truth=truth, true_path_rho=float(group[0]["true_path_rho"]),
                   n=n, seed_first=SEEDS[0], seed_last=SEEDS[-1], target_wrms=TARGET,
                   tolerance=TOL, epsilon=EPS, gap_floor=100.)
        for prefix in ("l2", "l1", "screened"):
            field = "screened147" if prefix == "screened" else prefix + "_call"
            calls = [r[field] for r in group]
            for call in ("bridge", "open", "abstain"):
                row[f"{prefix}_{call}"] = calls.count(call)
                row[f"{prefix}_{call}_rate"] = calls.count(call) / n
            row[f"{prefix}_wrong"] = calls.count("bridge" if truth == "open" else "open")
            row[f"{prefix}_wrong_rate"] = row[f"{prefix}_wrong"] / n
            if prefix != "screened":
                row[f"{prefix}_within_tol"] = sum(int(r[prefix + "_within_tol"]) for r in group)
        for metric in ("l2_wrms", "l2_path_rho", "l1_wrms", "l1_path_rho",
                       "locked_wrms", "delta_wrms", "delta_chi2"):
            values = np.array([float(r[metric]) for r in group])
            q1, med, q3 = np.quantile(values, [.25, .5, .75])
            for suffix, value in zip(("min", "q1", "median", "q3", "iqr", "max"),
                                     (values.min(), q1, med, q3, q3 - q1, values.max())):
                row[f"{metric}_{suffix}"] = value
        row.update(pooled)
        out.append(row)
    return out


METHODS = ("l2", "l1", "locked")


def save_grids(seed, fits, obs, means, errors):
    """Standard NPZ, incrementally populated; all numerical arrays, no pickle.

    Plot rho_l2, rho_l1, rho_locked with x_edges and z_edges (full mesh;
    first axis case). Audit arrays store the compact half-mesh log models
    and full predictions in [case, method, ...] order for every paired draw.
    """
    from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
    logs = np.array([[x[name].m for name in METHODS] for x in fits])
    pred = np.array([[x[name].y for name in METHODS] for x in fits])
    arrays = {f"log_models_{seed}": logs, f"predictions_{seed}": pred}
    if seed == SEED:
        gap = GAP.reshape(SHAPE)
        arrays.update(seed=seed, case=KEYS, methods=METHODS, seeds=SEEDS,
                      x_edges=np.r_[-X[:0:-1], X], z_edges=Z, x_edges_half=X,
                      gap_mask=np.c_[gap[:, ::-1], gap], gap_floor=100.,
                      cover=np.exp(obs[:, :, :9, :, 0].mean(axis=(1, 2, 3))),
                      periods=periods, stations=stations, scales=SCALE,
                      observation=obs, truth_mean=means, epsilon=EPS,
                      jacobian_relative_errors=errors,
                      jacobian_directions=["random", "seam"], modes=["TE", "TM"])
        for i, name in enumerate(METHODS):
            rho = np.exp(logs[:, i].reshape(len(KEYS), *SHAPE))
            arrays["rho_" + name] = np.concatenate((rho[:, :, ::-1], rho), axis=2)
    with ZipFile(DEMO, "x" if seed == SEED else "a") as z:
        for name, value in arrays.items():
            info = ZipInfo(name + ".npy")  # fixed timestamp
            info.compress_type = ZIP_DEFLATED
            with z.open(info, "w") as fp:
                np.lib.format.write_array(fp, np.asarray(value), allow_pickle=False)


def write_rows(path, items, first=True):
    with path.open("x" if first else "a", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(items[0]))
        if first:
            writer.writeheader()
        writer.writerows(items)


def run(pool):
    for path in (DRAWS, DEMO, SUMMARY):
        if path.exists():
            raise FileExistsError(f"{path}: use --verify or run in a fresh copy")
    t = time.perf_counter()
    errors = jacobian_errors(pool)
    print(f"Max relative adjoint error {errors.max():.4g}", flush=True)
    rule = Selective()
    start, locked_start = common_start(), None
    for seed in SEEDS:
        means, obs, meta = inputs(seed)
        result, fits = [], []
        for i, key in enumerate(KEYS):
            row, models = run_case(seed, key, means[i], obs[i], meta[i], start,
                                   locked_start, rule, pool)
            result.append(row)
            fits.append(models)
        if seed == SEED:
            # One pooled feasible warm start for BOTH cases for all later locks.
            locked_start = np.mean([x["locked"].m for x in fits], axis=0)
        save_grids(seed, fits, obs[:2], means[:2], errors)
        write_rows(DRAWS, result, first=seed == SEED)
        desc = " | ".join(f"{r['case']} L2/L1={r['l2_path_rho']:.3f}/{r['l1_path_rho']:.3f}"
                          f" dWRMS={r['delta_wrms']:+.6f} {r['screened147']}" for r in result)
        print(f"{seed} {desc} ({time.perf_counter() - t:.0f}s)", flush=True)
    write_rows(SUMMARY, summarize(read_csv(DRAWS)))


def refit_demo(pool):
    """Independent cold-start certification, not an archive warm start."""
    import contextlib
    import io
    from smooth_inversion_compare import invert

    _, obs, _ = inputs(SEED)
    with np.load(DEMO, allow_pickle=False) as a:
        logs, pred = a[f"log_models_{SEED}"], a[f"predictions_{SEED}"]
        for i, key in enumerate(KEYS):
            with contextlib.redirect_stdout(io.StringIO()):
                m, cover, y, history = invert(obs[i], pool)
            ref = read_csv(DRAWS)[i]
            assert ref["case"] == key and int(ref["noise_seed"]) == SEED
            assert len(history) - 1 == int(ref["l2_steps"])
            assert cover == float(ref["fit_cover"])
            np.testing.assert_allclose(m, logs[i, 0], rtol=0., atol=1.e-7)
            np.testing.assert_allclose(y, pred[i, 0], rtol=0., atol=2.e-7)
            wrms = rms((y - obs[i]) / SCALE)
            path = bottleneck(m)[0]
            np.testing.assert_allclose([wrms, path],
                                       [float(ref["l2_wrms"]), float(ref["l2_path_rho"])],
                                       rtol=0., atol=2.e-8)
            print(f"{key} cold L2: {len(history) - 1} steps, WRMS {wrms:.12f}, "
                  f"path {path:.12f}, max |dm|={np.max(abs(m - logs[i, 0])):.3g}",
                  flush=True)


def verify(pool, replay_all=False):
    """Independently rebuild observations, decisions, paths, WRMS and summary.

    Always re-forward all six seed-18 images. --replay-all does this for all
    120 models; the ordinary audit checks all 120 stored predictions as well.
    """
    records = read_csv(DRAWS)
    summary = read_csv(SUMMARY)
    assert len(records) == len(KEYS) * len(SEEDS) and len(summary) == len(KEYS)
    rule = Selective()
    ref = {r["case"]: r for r in read_csv(DATA / "smooth_summary.csv")}
    largest = 0.
    with np.load(DEMO, allow_pickle=False) as a:
        assert int(a["seed"]) == SEED and float(a["epsilon"]) == EPS
        assert tuple(a["case"]) == KEYS and tuple(a["methods"]) == METHODS
        gap = GAP.reshape(SHAPE)
        np.testing.assert_array_equal(a["gap_mask"], np.c_[gap[:, ::-1], gap])
        np.testing.assert_array_equal(a["stations"], stations)
        np.testing.assert_array_equal(a["periods"], periods)
        np.testing.assert_array_equal(a["seeds"], SEEDS)
        np.testing.assert_array_equal(a["x_edges"], np.r_[-X[:0:-1], X])
        np.testing.assert_array_equal(a["z_edges"], Z)
        np.testing.assert_array_equal(a["scales"], SCALE)
        err = a["jacobian_relative_errors"]
        assert err.shape == (2, 2) and np.all(err < 5.e-4)
        for k, seed in enumerate(SEEDS):
            means, observations, meta = inputs(seed)
            if seed == SEED:
                np.testing.assert_array_equal(a["observation"], observations[:2])
                np.testing.assert_array_equal(a["truth_mean"], means[:2])
            logs, pred = a[f"log_models_{seed}"], a[f"predictions_{seed}"]
            assert logs.shape == (2, 3, P) and pred.shape == (2, 3, 2, 17, 12, 2)
            np.testing.assert_allclose(observations[0] - means[0], observations[1] - means[1],
                                       rtol=0., atol=2.e-14)
            for i, key in enumerate(KEYS):
                r = records[k * 2 + i]
                obs = observations[i]
                assert (r["case"], int(r["noise_seed"])) == (key, seed)
                assert (r["screened147"], r["reason"]) == screen(obs, rule)
                assert r["truth"] == NAMES[int(meta[i]["label"])]
                assert float(r["true_path_rho"]) == truth_path(meta[i])
                cover = float(np.exp(obs[:, :9, :, 0].mean()))
                assert float(r["fit_cover"]) == cover and int(r["n_data"]) == 816
                assert float(r["l2_alpha"]) == float(r["locked_alpha"]) > 0.
                assert r["locked_stop"] == "fixed_alpha"
                assert float(r["target_wrms"]) == TARGET and float(r["epsilon"]) == EPS
                np.testing.assert_allclose(float(r["noise_wrms"]), rms((obs - means[i]) / SCALE),
                                           rtol=1.e-13)
                assert np.all((logs[i] >= LOW - 1.e-12) & (logs[i] <= HIGH + 1.e-12))
                assert np.all(logs[i, 2] >= GAP_LOW - 1.e-12)
                gap_rho = np.exp(logs[i, 2, GAP])
                np.testing.assert_allclose(gap_rho.min(), float(r["locked_gap_min"]), rtol=1.e-12)
                assert int(r["locked_n_active"]) == np.count_nonzero(gap_rho <= 100. + 1.e-8)
                for j, name in enumerate(METHODS):
                    m, y = logs[i, j], pred[i, j]
                    if seed == SEED or replay_all:
                        check = forward(m, cover, pool)[0]
                        np.testing.assert_allclose(check, y, rtol=0., atol=2.e-7)
                        largest = max(largest, np.max(abs(check - y)))
                    if seed == SEED:
                        half = np.exp(m.reshape(SHAPE))
                        np.testing.assert_allclose(a["rho_" + name][i], np.c_[half[:, ::-1], half])
                    path, centre = bottleneck(m)
                    if name != "locked":
                        close = abs(float(r[name + "_wrms"]) - TARGET) <= TOL
                        assert int(r[name + "_within_tol"]) == int(close)
                    assert r[name + "_call"] == NAMES[int(path < 10.)]
                    residual = (y - obs) / SCALE
                    fields = ["wrms", "wrms_te", "wrms_tm", "chi2", "path_rho",
                              "min_centre", "roughness"]
                    actual = [rms(residual), rms(residual[0]), rms(residual[1]),
                              float(np.sum(residual ** 2)), path, centre,
                              np.linalg.norm(D @ (m - HOST))]
                    np.testing.assert_allclose([float(r[name + "_" + f]) for f in fields],
                                               actual, rtol=2.e-13, atol=1.e-12)
                for suffix in ("wrms", "chi2"):
                    expected = float(r["locked_" + suffix]) - float(r["l2_" + suffix])
                    assert float(r["delta_" + suffix]) == expected
                if seed == SEED:
                    for suffix in ("wrms", "path_rho"):
                        np.testing.assert_allclose(float(r["l2_" + suffix]),
                                                   float(ref[key][suffix]), rtol=0., atol=2.e-8)
                    assert r["l2_call"] == ref[key]["image"]
                    assert r["screened147"] == ref[key]["screened147"]
    assert summary == [{k: str(v) for k, v in row.items()} for row in summarize(records)]
    print(f"Verified {len(records)} draws, {3 * len(records)} predictions; "
          f"max replay |dy|={largest:.3g}; max Jacobian error={err.max():.3g}")
    for r in summary:
        print(r["case"], "bridge counts L2/L1:", r["l2_bridge"], r["l1_bridge"],
              "screen B/O/A:", r["screened_bridge"], r["screened_open"], r["screened_abstain"],
              "within tolerance:", r["l2_within_tol"], r["l1_within_tol"])
    for score in ("delta_wrms", "delta_chi2"):
        print(score, *(f"{s}={summary[0][score + '_' + s]}" for s in
                        ("auc", "best_cut_gt", "best_error_rate", "overlap_fraction")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=17, choices=range(1, 18))
    parser.add_argument("--verify", action="store_true", help="read-only verification")
    parser.add_argument("--replay-all", action="store_true",
                        help="read-only re-forward of all 120 saved images")
    parser.add_argument("--refit-seed18", action="store_true",
                        help="read-only cold-start verification with the original L2 solver")
    args = parser.parse_args()
    complete = all(path.is_file() for path in (DRAWS, DEMO, SUMMARY))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if not (complete or args.verify or args.replay_all or args.refit_seed18):
            run(pool)
        verify(pool, args.replay_all)
        if args.refit_seed18:
            refit_demo(pool)


if __name__ == "__main__":
    main()

