"""Wave 5, Umatilla 10% / L1_IRLS. Run from the project root with python -B.

This shard only reads the Wave 4 code and archive. Each solve has its own
secants, damping and stability counter; only forward/Jacobian pairs can be
reused by the original solver, and only if clipping leaves a seed unchanged.
"""
import os
import sys

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import hashlib
import json
import platform
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
STANDALONE = (HERE.parent / "field_profile_demo.py").is_file()
REPO = HERE.parent if STANDALONE else (HERE.parents[1] / "MT-connectivity-GJI")
SHARDS = (HERE / "shards") if STANDALONE else HERE
sys.path.insert(0, str(REPO))

import field_profile_demo as fpd
import numpy as np
import scipy

TAG = "10pct_IRLS"
OUT = SHARDS / ("uma_" + TAG + ".json")
ARCHIVE = OUT.with_suffix(".npz")
SOURCE = REPO / "data" / "umatilla_profile_models.npz"
SOURCE_SHA = "802f2aeb64a65c3a7e8d6824f9cbd8f36a08cc2f840839951defdc44d957d7ec"
ERR, REG = 2, 1
MAX_STEPS, MAX_ROUNDS = 240, 4
PG_TOL, J_TOL = 1.e-5, 1.e-6
SHORT = ("free", "conn", "disconn")
LABELS = ("halfspace_100", "wave4_free", "wave4_conn_unconstrained",
          "wave4_disconn_unconstrained")
MASKS = ("roi", "anchors", "link", "barrier")
FINE_FIELDS = ("wrms_free", "wrms_conn", "wrms_disconn", "delta_wrms", "delta_chi2", "verdict")
require = fpd.require


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    """Check provenance, observed data, geometry and indices before fitting."""
    require(sha(SOURCE) == SOURCE_SHA and SOURCE == fpd.MODELS, "Unexpected Wave 4 archive")
    require((fpd.ERRORS[ERR], fpd.PENALTIES[REG]) == ("10pct", "L1_IRLS"), "Indices")
    require((fpd.LAMBDA, fpd.TV_EPS, fpd.STEP_TOL, fpd.HOST) == (4., .05, 1.e-5, 100.),
            "Solver constants changed")
    a, geo, _ = fpd.observations()
    engine = fpd.ProfileEngine(a["stations_km"], a["periods_s"])
    with np.load(SOURCE, allow_pickle=False) as z:
        for k, val in a.items():
            if np.issubdtype(np.asarray(val).dtype, np.number):
                np.testing.assert_allclose(z[k], val, rtol=1.e-12, atol=1.e-11)
            else:
                np.testing.assert_array_equal(z[k], val)
        for k, val in (("x_edges_km", engine.X), ("z_edges_km", engine.Z),
                       ("tm_x_edges_km", engine.x), ("tm_z_edges_km", engine.z),
                       ("te_modes", engine.modes), ("error_models", fpd.ERRORS),
                       ("regularizers", fpd.PENALTIES), ("hypotheses", fpd.CASES),
                       ("trace_columns", fpd.TRACE)):
            np.testing.assert_array_equal(z[k], val)
        require(engine.shape == (15, 26) and geo["n_data"] == 600 and len(fpd.TRACE) == 9,
                "Unexpected mesh, data count or trace columns")
        masks = {k: z[k] for k in MASKS}
        for k, n in zip(MASKS, (39, 2, 13, 3)):
            v = masks[k]
            require(v.shape == engine.shape and v.dtype == bool and v.sum() == n, k)
            v.flags.writeable = False
        old = {k: z[k][ERR, REG] for k in ("log_rho", "predicted", "trace", "steps", "stop_reason")}
        l2 = z["trace"][ERR, 0][np.arange(3), z["steps"][ERR, 0], 1]
    return a, engine, masks, old, float(l2[2] - l2[1])


def relative_changes(t):
    return ((t[:-1, 2] - t[1:, 2]) / t[:-1, 2], abs(t[1:, 1] / t[:-1, 1] - 1.))


def check_trace(t, steps, reason, limit):
    """Replay the stopping rule, including precedence and the first stopping index."""
    require(t.shape == (steps + 1, 9) and 0 <= steps <= limit, "Trace length")
    require(np.isfinite(t).all() and np.all(t[-1, 4:] == 0.), "Nonfinite or padded trace")
    np.testing.assert_array_equal(t[:, 0], np.arange(steps + 1))
    require(np.all(np.diff(t[:, 2]) < 0.), "Non-descending J")
    tau, frac, rej, ratio, size = t[:-1, 4:].T
    require(np.all((tau > 0) & (frac > 0) & (frac <= 1) & (rej >= 0) & (rej <= 8)
                   & (rej == np.floor(rej)) & (ratio >= 1.e-4 - 1.e-14) & (size <= 1.5 + 1.e-12)),
            "Invalid accepted step")
    dj, dw = relative_changes(t)
    small = (dj < fpd.STEP_TOL) & (dw < fpd.STEP_TOL)
    for i, pg in enumerate(t[:, 3]):
        if pg < PG_TOL:
            stop = "stationary"
        elif i >= 2 and small[i-1] and small[i-2]:
            stop = "stable_objective_and_wrms"
        elif i == limit:
            stop = "iteration_limit"
        else:
            continue
        require(i == steps and stop == reason, "Inconsistent termination")
        return
    raise ValueError("Premature stop")


def check_endpoint(engine, a, masks, case, model, y, jac, row):
    """Rebuild the objective and projected half-gradient in the solver's units."""
    m = model.ravel()
    lo, hi = fpd.bounds_for(engine, masks, case)
    require(np.all((m >= lo) & (m <= hi)), "Infeasible endpoint")
    path = fpd.bottleneck(m, masks)
    require(case != 1 or path <= 10. + 1.e-9, "Missing link")
    require(case != 2 or path >= 100. - 1.e-9, "Barrier bypass")
    mask = a["mask"]
    scale = fpd.weight_scale(a, ERR)
    sigma = a["sigma"][ERR][:, mask, :] * np.sqrt(scale)
    r = ((y[:, mask, :] - a["observation"][:, mask, :]) / sigma).ravel()
    j = (jac[:, mask, :, :] / sigma[..., None]).reshape(-1, engine.p)
    d = engine.D @ (m - np.log(fpd.HOST))
    grad = j.T @ r + fpd.LAMBDA * (engine.D.T @ (d / np.hypot(d, fpd.TV_EPS)))
    pg = np.max(abs(m - np.clip(m - grad, lo, hi)))
    obj = r @ r + fpd.LAMBDA * fpd.regularizer(d, True)
    wrms = np.sqrt(scale * (r @ r) / r.size)
    np.testing.assert_allclose([wrms, obj, pg], row[1:4], rtol=1.e-12, atol=1.e-11)
    return path


def baseline(engine, a, masks, old, pool):
    """Use archived terminal rows (not padding); independently solve for y and dy/dm."""
    summary, seeds = {}, []
    for case, key in enumerate(SHORT):
        n, stop = int(old["steps"][case]), str(old["stop_reason"][case])
        t = old["trace"][case, :n+1]
        check_trace(t, n, stop, 60)
        m = old["log_rho"][case].ravel()
        y, jac = engine.forward(m, True, pool=pool)
        np.testing.assert_allclose(y, old["predicted"][case], rtol=0., atol=1.e-12)
        check_endpoint(engine, a, masks, case, m, y, jac, t[-1])
        wrms, obj, pg = t[-1, 1:4]
        for name, value in (("wrms", wrms), ("j", obj), ("steps", n), ("stop", stop), ("pg", pg)):
            summary[name + "_" + key] = value
        seeds.append(fpd.Fit(m, y, jac, wrms, obj, [], stop))
    summary["delta_wrms"] = summary["wrms_disconn"] - summary["wrms_conn"]
    gap = summary["j_free"] - summary["j_conn"]
    require(abs(gap - .497) < .0005 and summary["delta_wrms"] > 0., "Wave 4 mismatch")
    print(f"Wave 4 verified: Jfree-Jconn={gap:.17g}, Dwrms={summary['delta_wrms']:+.12f}", flush=True)
    return summary, seeds


def sign_row(label, trio):
    f, c, d = trio
    return dict(init_label=label, free_j=f.objective, free_wrms=f.wrms,
                conn_j=c.objective, conn_wrms=c.wrms, disconn_j=d.objective,
                disconn_wrms=d.wrms, delta_wrms=d.wrms-c.wrms)


def solve(engine, a, masks, seeds, pool):
    """Four physical-box starts, two conditional fits per endpoint, then closure."""
    runs, arrays, fits = [], {}, {}

    def run(uid, phase, label, case, start):
        require(uid not in fits, "Duplicate ID")
        box = fpd.physical_bounds(engine) if case == 0 else fpd.bounds_for(engine, masks, case)
        before = perf_counter()
        fit = fpd.invert(engine, a, ERR, bool(REG), box, start, pool, max_steps=MAX_STEPS)
        elapsed = perf_counter() - before
        t = np.array([[row.get(k, 0.) for k in fpd.TRACE] for row in fit.trace], dtype=np.float64)
        n = len(fit.trace) - 1
        check_trace(t, n, fit.reason, MAX_STEPS)
        if case == 0 and isinstance(start, fpd.Fit):
            np.testing.assert_allclose(t[0, 1:3], [start.wrms, start.objective], rtol=1.e-13)
        path = check_endpoint(engine, a, masks, case, fit.m, fit.y, fit.jac, t[-1])
        r = fpd.residual(fit.y, a, ERR)
        te, tm = np.sqrt(np.mean(r*r, axis=(1, 2)))
        runs.append(dict(run_id=uid, phase=phase, init_label=label, constraint=fpd.CASES[case],
                         steps=n, stop_reason=fit.reason, final_pg=t[-1, 3], final_j=fit.objective,
                         final_wrms=fit.wrms, final_chi2=np.sum(r*r), wrms_te=te, wrms_tm=tm,
                         bottleneck_ohm_m=path, runtime_s=elapsed, npz_key=uid))
        arrays[uid+"__log_rho"] = fit.m.reshape(engine.shape)
        arrays[uid+"__predicted"] = fit.y
        arrays[uid+"__trace"] = t
        fits[uid] = fit
        return uid

    def pair(free, label, phase):
        return (free,) + tuple(run(SHORT[h]+"_"+label, phase,
                                   label if phase == "start_constrained_check" else "best_free",
                                   h, fits[free]) for h in (1, 2))

    def objective(uid):
        return fits[uid].objective

    starts = [np.full(engine.p, np.log(100.)), *seeds]
    free_ids = []
    for label, seed in zip(LABELS, starts):
        uid = run("free_"+label, "multistart_free", label, 0, seed)
        free_ids.append(uid)
        print(f"{uid}: {runs[-1]['steps']} steps, J={objective(uid):.9f}", flush=True)
    best = min(free_ids, key=objective)
    audit = []
    for label, uid in zip(LABELS, free_ids):
        triple = pair(uid, label, "start_constrained_check")
        audit.append(sign_row(label, [fits[k] for k in triple]))
        if uid == best:
            selected = triple
        print(f"Paired {label}: Dwrms={audit[-1]['delta_wrms']:+.10f}", flush=True)

    rounds = 0
    while rounds < MAX_ROUNDS:
        low = min(selected[1:], key=objective)
        if objective(low) >= objective(selected[0]) - J_TOL:
            break
        rounds += 1
        origin = "closure_from_" + ("conn" if low == selected[1] else "disconn")
        label = f"closure_{rounds}"
        uid = run("free_"+label, "closure_free", origin, 0, fits[low])
        require(objective(uid) <= objective(low) + 1.e-8, "Released fit went uphill")
        if objective(uid) >= objective(selected[0]):
            break
        selected = pair(uid, label, "final_constrained")
        print(f"{label} {origin}: Jfree={objective(uid):.10f}", flush=True)
    require(objective(selected[0]) == min(r["final_j"] for r in runs if r["constraint"] == "free"),
            "Free selection error")
    for r in runs:
        if r["run_id"] in selected[1:]:
            r["phase"], r["init_label"] = "final_constrained", "best_free"
    gap = objective(selected[0]) - min(map(objective, selected[1:]))
    group = dict(error_model=fpd.ERRORS[ERR], error_idx=ERR, regularizer=fpd.PENALTIES[REG],
                 reg_idx=REG, runs=runs, selected_best_free_run_id=selected[0],
                 selected_conn_run_id=selected[1], selected_disconn_run_id=selected[2],
                 closure_rounds=rounds, j_free_le_min_constrained=bool(gap <= J_TOL),
                 j_free_minus_min_constrained=gap, per_start_sign_audit=audit)
    return group, arrays, selected


def verify_arrays(z, arrays, runs):
    require(set(z.files) == set(arrays) and len(z.files) == 3 * len(runs), "NPZ membership")
    for r in runs:
        prefix = r["npz_key"] + "__"
        for part, shape in (("log_rho", (15, 26)), ("predicted", (2, 20, 8, 2)),
                            ("trace", (r["steps"] + 1, 9))):
            k = prefix + part
            v = z[k]
            require(v.shape == shape and v.dtype == np.float64 and np.isfinite(v).all(), k)
            np.testing.assert_array_equal(v, arrays[k])
        t = z[prefix+"trace"]
        check_trace(t, r["steps"], r["stop_reason"], MAX_STEPS)
        np.testing.assert_array_equal(t[-1, 1:4], [r["final_wrms"], r["final_j"], r["final_pg"]])


def replay(engine, a, pool, group, arrays, selected):
    """Fresh forward solves on the serialized images; no inversion on the finer mesh."""
    pred, models = {}, {}
    with np.load(ARCHIVE, allow_pickle=False) as z:
        verify_arrays(z, arrays, group["runs"])
        for r in group["runs"]:
            k = r["npz_key"]
            m = z[k+"__log_rho"]
            y = engine.forward(m, pool=pool)[0]
            np.testing.assert_allclose(y, z[k+"__predicted"], rtol=0., atol=1.e-12)
            res = fpd.residual(y, a, ERR)
            chi2 = np.sum(res**2)
            err = abs(np.sqrt(chi2 / res.size) - r["final_wrms"])
            require(err < 1.e-12, k + ": WRMS replay")
            r["replay_abs_wrms_error"] = err
            d = engine.D @ (m.ravel() - np.log(fpd.HOST))
            obj = chi2 / fpd.weight_scale(a, ERR) + fpd.LAMBDA * fpd.regularizer(d, True)
            np.testing.assert_allclose([obj, chi2], [r["final_j"], r["final_chi2"]], rtol=1.e-13)
            pred[k], models[k] = y, m
    group["gate_metrics"] = fpd.gate_metrics([pred[k] for k in selected], a, ERR)
    fine = fpd.ProfileEngine(engine.sites, engine.periods, level=2)
    yf = [fine.forward(models[k], pool=pool)[0] for k in selected]
    fm = fpd.gate_metrics(yf, a, ERR)
    group["refined_check"] = {"refined_"+k: fm[k] for k in FINE_FIELDS}


def notes(group, arrays, selected, l2delta):
    b, g, fine = group["wave4_baseline"], group["gate_metrics"], group["refined_check"]
    ds = [s["delta_wrms"] for s in group["per_start_sign_audit"]]
    pos, neg = sum(d > 0. for d in ds), sum(d < 0. for d in ds)
    gap = group["j_free_minus_min_constrained"]
    runs = {r["run_id"]: r for r in group["runs"]}
    all_gap = runs[selected[0]]["final_j"] - min(
        r["final_j"] for r in runs.values() if r["constraint"] != "free")
    stable = sum(r["stop_reason"] == "stable_objective_and_wrms" for r in runs.values())
    stationary = sum(r["stop_reason"] == "stationary" for r in runs.values())
    text = [
        f"Wave 4 terminal traces: J_free - J_conn = {b['j_free']-b['j_conn']!s}; "
        f"10pct L2 delta_WRMS = {l2delta!s}.",
        "All masks read unchanged from the Wave 4 NPZ. Each pair starts from its own physical-box "
        "free endpoint; no selection by WRMS. Delta = disconnected minus connected.",
        f"Four starts: {pos} positive, {neg} negative, {4-pos-neg} zero; "
        f"range [{min(ds):+.12g}, {max(ds):+.12g}]. Selected coarse/fine deltas "
        f"{g['delta_wrms']:+.12g}/{fine['refined_delta_wrms']:+.12g}.",
        f"Free J minus lower paired constrained J = {gap!s} (tolerance {J_TOL:g}); "
        "this is not a global optimality test. Stability is not projected-gradient stationarity.",
        f"Selected {selected[0]} minus the lowest J across all constrained runs: {all_gap!s}. "
        f"Stops: {stable} stable, {stationary} stationary, {len(runs)-stable-stationary} at limit.",
        f"Gate 1 {g['gate1']}; gate 2 {g['gate2']}; {g['verdict']}.",
    ]
    # Do not hide local ordering failures when the best-free comparison succeeds.
    for s in group["per_start_sign_audit"]:
        uid = "free_" + s["init_label"]
        local_gap = s["free_j"] - min(s["conn_j"], s["disconn_j"])
        if uid == selected[0] or local_gap <= J_TOL:
            continue
        t = arrays[uid+"__trace"]
        text.append(f"Nonselected {s['init_label']}: paired J_free - min(J_constrained) = "
                    f"{local_gap!s}, free pg={t[-1,3]!s}, stop={runs[uid]['stop_reason']}.")
        if runs[uid]["stop_reason"] == "stable_objective_and_wrms":
            dj, dw = relative_changes(t)
            text.append(f"Last two free steps: tau={t[-3:-1,4].tolist()}, "
                        f"relative J decreases={dj[-2:].tolist()}, "
                        f"absolute relative WRMS changes={dw[-2:].tolist()}.")
    if any(s["free_j"] > min(s["conn_j"], s["disconn_j"]) + J_TOL
           for s in group["per_start_sign_audit"]):
        text.append("The traces document the stopping test, not whether damping caused early stopping.")
    if gap > 0.:
        text.append("A residual J inversion remains. Last two accepted steps per selected run "
                    "(tau, rejections, relative J decrease, absolute relative WRMS change, max log step):")
        for k in selected:
            t = arrays[k+"__trace"]
            dj, dw = relative_changes(t)
            tail = [(float(row[4]), int(row[6]), float(j), float(w), float(row[8]))
                    for row, j, w in zip(t[:-1][-2:], dj[-2:], dw[-2:])]
            status = next(r["stop_reason"] for r in group["runs"] if r["run_id"] == k)
            text.append(f"{k}: stop={status}, pg={t[-1,3]!s}, peak tau={t[:,4].max()!s}, {tail}.")
        t = arrays[selected[0]+"__trace"]
        dj, dw = relative_changes(t)
        if len(dj) >= 2 and t[-1, 3] >= PG_TOL and np.all(
                (dj[-2:] < fpd.STEP_TOL) & (dw[-2:] < fpd.STEP_TOL)):
            text.append("Free stopped at tiny >= 2 despite pg above tolerance. " +
                        ("Elevated final damping relative to tau=1 is consistent with small steps, "
                         "but does not prove causation." if np.max(t[-3:-1, 4]) > 1. else
                         "Neither terminal accepted step had tau above the initial 1."))
    return " ".join(text)


def report(group):
    print("Start                         Jfree          WRMS F       WRMS C       WRMS D       D-C")
    for s in group["per_start_sign_audit"]:
        print(f"{s['init_label']:28s} {s['free_j']:13.6f} {s['free_wrms']:12.8f} "
              f"{s['conn_wrms']:12.8f} {s['disconn_wrms']:12.8f} {s['delta_wrms']:+.9f}")
    print("Selected runs                     steps      J             WRMS         pg      stop")
    for field in ("selected_best_free_run_id", "selected_conn_run_id", "selected_disconn_run_id"):
        r = next(v for v in group["runs"] if v["run_id"] == group[field])
        print(f"{r['run_id']:34s} {r['steps']:3d} {r['final_j']:15.8f} {r['final_wrms']:.10f} "
              f"{r['final_pg']:.6g} {r['stop_reason']}")
    g, f = group["gate_metrics"], group["refined_check"]
    print(f"Closure={group['closure_rounds']}; Jfree-min={group['j_free_minus_min_constrained']:+.12g}; "
          f"consistent={group['j_free_le_min_constrained']}")
    print(f"Coarse D={g['delta_wrms']:+.10f}, limit={g['wrms_limit']:.9f}: {g['verdict']}")
    print(f"Refined D={f['refined_delta_wrms']:+.10f}: {f['refined_verdict']}")
    worst = max(r["replay_abs_wrms_error"] for r in group["runs"])
    print(f"Reopened JSON/NPZ: {len(group['runs'])} complete finite traces, max replay error={worst:.3g}")


def main():
    source_code = Path(fpd.__file__)
    code_sha = sha(source_code)
    a, engine, masks, old, l2delta = inputs()
    with ThreadPoolExecutor(max_workers=3) as pool:
        base, seeds = baseline(engine, a, masks, old, pool)
        group, arrays, selected = solve(engine, a, masks, seeds, pool)
        group["wave4_baseline"] = base
        np.savez_compressed(ARCHIVE, **arrays)
        replay(engine, a, pool, group, arrays, selected)
    group["notes"] = notes(group, arrays, selected, l2delta)
    config = dict(max_steps=MAX_STEPS, step_tol=fpd.STEP_TOL, pg_tol=PG_TOL, tv_eps=fpd.TV_EPS,
                  j_consistency_tol=J_TOL, masks_source=SOURCE.relative_to(REPO).as_posix())
    config["lambda"] = fpd.LAMBDA
    env = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    data = dict(shard=TAG, command="python -B wave5/run_uma_10pct_IRLS.py",
                environment=env, config=config, groups=[group])
    payload = json.dumps(data, default=fpd.as_json, indent=2, allow_nan=False) + "\n"
    OUT.write_text(payload, encoding="utf-8", newline="\n")
    saved = json.loads(OUT.read_text(encoding="utf-8"))
    require(saved == json.loads(payload), "JSON round trip")
    final = saved["groups"][0]
    with np.load(ARCHIVE, allow_pickle=False) as z:
        verify_arrays(z, arrays, final["runs"])
        for r in final["runs"]:
            res = fpd.residual(z[r["npz_key"]+"__predicted"], a, ERR)
            require(abs(np.sqrt(np.mean(res**2))-r["final_wrms"]) < 1.e-12
                    and r["replay_abs_wrms_error"] < 1.e-12, "Read-back WRMS")
    require(sha(SOURCE) == SOURCE_SHA and sha(source_code) == code_sha, "Wave 4 inputs changed")
    report(final)


if __name__ == "__main__":
    main()
