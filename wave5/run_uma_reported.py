"""Wave 5: reported-error Umatilla multistart fits on the fixed Wave 4 target.

From the project root: python -B wave5/run_uma_reported.py
The upstream solver is imported read-only. Neither fit_all nor audit is called:
both would select a target, whereas this experiment must keep the original one.
"""
import os
import sys

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import hashlib
import json
import platform
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
STANDALONE = (HERE.parent / "field_profile_demo.py").is_file()
REPO = HERE.parent if STANDALONE else (HERE.parents[1] / "MT-connectivity-GJI")
SHARDS = (HERE / "shards") if STANDALONE else HERE
sys.path.insert(0, str(REPO))
import field_profile_demo as fpd

SOURCE = "data/umatilla_profile_models.npz"
ARCHIVE = REPO / SOURCE
ARCHIVE_SHA = "802f2aeb64a65c3a7e8d6824f9cbd8f36a08cc2f840839951defdc44d957d7ec"
JSON = SHARDS / "uma_reported.json"
NPZ = SHARDS / "uma_reported.npz"
ERROR, MAX_STEPS, PG_TOL, J_TOL = 0, 240, 1.e-5, 1.e-6
MASKS = ("roi", "anchors", "link", "barrier")
SHORT = ("free", "conn", "disconn")
STARTS = ("halfspace_100", "wave4_free", "wave4_conn_unconstrained",
          "wave4_disconn_unconstrained")
REFINED = ("wrms_free", "wrms_conn", "wrms_disconn", "delta_wrms",
           "delta_chi2", "verdict")


def inputs():
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == ARCHIVE_SHA
    assert fpd.STEP_TOL == 1.e-5 and fpd.LAMBDA == 4. and fpd.TV_EPS == .05
    assert fpd.HOST == 100. and fpd.ERRORS[ERROR] == "reported"
    assert fpd.PENALTIES == ("L2", "L1_IRLS") and len(fpd.TRACE) == 9
    a, _, _ = fpd.observations()
    engine = fpd.ProfileEngine(a["stations_km"], a["periods_s"])
    assert engine.shape == (15, 26) and a["mask"].sum() == 150
    with np.load(ARCHIVE, allow_pickle=False) as old:
        for k, v in dict(**a, x_edges_km=engine.X, z_edges_km=engine.Z,
                         tm_x_edges_km=engine.x, tm_z_edges_km=engine.z,
                         te_modes=engine.modes, trace_columns=fpd.TRACE,
                         regularizers=fpd.PENALTIES, hypotheses=fpd.CASES,
                         error_models=fpd.ERRORS).items():
            np.testing.assert_array_equal(old[k], v, err_msg=k)
        masks = {k: old[k].copy() for k in MASKS}
        for k, mask in masks.items():
            assert mask.shape == engine.shape and mask.dtype == np.bool_
            np.testing.assert_array_equal(mask, old[k])
            mask.setflags(write=False)
        saved = {k: old[k][ERROR] for k in
                 ("log_rho", "predicted", "trace", "steps", "stop_reason")}
    assert saved["log_rho"].shape == (2, 3, *engine.shape)
    return a, engine, masks, saved


def endpoint(engine, a, reg, bounds, m, y, jac):
    """Exactly the residual scaling and projected half-gradient in invert()."""
    lo, hi = bounds
    assert np.all((lo <= m) & (m <= hi))
    mask = a["mask"]
    scale = fpd.weight_scale(a, ERROR)
    sigma = a["sigma"][ERROR][:, mask, :]*np.sqrt(scale)
    r = ((y[:, mask, :]-a["observation"][:, mask, :])/sigma).ravel()
    J = (jac[:, mask, :, :]/sigma[..., None]).reshape(-1, engine.p)
    d = engine.D@(m-np.log(fpd.HOST))
    wrms = np.sqrt(scale*(r@r)/len(r))
    obj = r@r + fpd.LAMBDA*fpd.regularizer(d, bool(reg))
    grad = J.T@r + fpd.LAMBDA*(engine.D.T@(d/np.hypot(d, fpd.TV_EPS) if reg else d))
    pg = np.max(abs(m-np.clip(m-grad, lo, hi)))
    return wrms, obj, pg


def check_trace(t, n, stop, limit):
    assert t.shape == (n+1, len(fpd.TRACE)) and np.isfinite(t).all()
    np.testing.assert_array_equal(t[:, 0], np.arange(n+1))
    assert np.all(np.diff(t[:, 2]) < 0.) and np.all(t[-1, 4:] == 0.)
    stable = ((-np.diff(t[:, 2])/t[:-1, 2] < fpd.STEP_TOL) &
              (abs(t[1:, 1]/t[:-1, 1]-1.) < fpd.STEP_TOL))
    tiny = np.zeros(n+1, dtype=bool)
    tiny[2:] = stable[:-1] & stable[1:]
    stationary = t[:, 3] < PG_TOL
    assert not (stationary | tiny)[:-1].any() and n <= limit
    expected = ("stationary" if stationary[-1] else "stable_objective_and_wrms"
                if tiny[-1] else "iteration_limit")
    assert stop == expected and (stop != "iteration_limit" or n == limit)


def baseline(engine, a, reg, masks, saved, pool):
    """Rebuild all three Wave 4 Jacobians; retain them for the released starts."""
    out, starts = {}, [np.full(engine.p, np.log(100.0))]
    for case, short in enumerate(SHORT):
        idx = reg, case
        m = saved["log_rho"][idx].ravel()
        n = int(saved["steps"][idx])
        reason = str(saved["stop_reason"][idx])
        t = saved["trace"][idx][:n+1]
        check_trace(t, n, reason, fpd.MAX_STEPS)
        y, jac = engine.forward(m, True, pool=pool)
        np.testing.assert_array_equal(y, saved["predicted"][idx])
        state = endpoint(engine, a, reg, fpd.bounds_for(engine, masks, case), m, y, jac)
        np.testing.assert_allclose(state, t[-1, 1:4], rtol=1.e-12, atol=1.e-12)
        wrms, obj, pg = state
        for key, val in zip(("wrms", "j", "pg", "steps", "stop"), (*state, n, reason)):
            out[key+"_"+short] = val
        starts.append(fpd.Fit(m, y, jac, wrms, obj, []))
    out["delta_wrms"] = out["wrms_disconn"]-out["wrms_conn"]
    return out, starts


def check_model(m, masks, bounds, case):
    lo, hi = bounds
    assert np.all((lo <= m) & (m <= hi))
    path = fpd.bottleneck(m, masks)
    if case == 1:
        assert path <= 10.+1.e-9
    if case == 2:
        assert path >= 100.-1.e-9
    return path


def group(reg, a, engine, fine, masks, saved, pool, arrays):
    name = fpd.PENALTIES[reg]
    old, starts = baseline(engine, a, reg, masks, saved, pool)
    runs, fits, pairs = [], {}, {}
    print(f"{name} free (steps/J):", end="", flush=True)

    def run(rid, phase, label, case, start):
        assert rid not in fits
        bounds = (fpd.bounds_for(engine, masks, case) if case
                  else fpd.physical_bounds(engine))
        begin = perf_counter()
        fit = fpd.invert(engine, a, ERROR, bool(reg), bounds, start, pool,
                         max_steps=MAX_STEPS)
        elapsed = perf_counter()-begin
        t = np.asarray([[row.get(k, 0.) for k in fpd.TRACE] for row in fit.trace],
                       dtype=np.float64)
        n = len(t)-1
        check_trace(t, n, fit.reason, MAX_STEPS)
        state = endpoint(engine, a, reg, bounds, fit.m, fit.y, fit.jac)
        np.testing.assert_allclose(state, t[-1, 1:4], rtol=1.e-12, atol=1.e-12)
        path = check_model(fit.m, masks, bounds, case)
        # Independent forward-only replay, even for unselected audit trajectories.
        y = engine.forward(fit.m, pool=pool)[0]
        np.testing.assert_array_equal(y, fit.y)
        r = fpd.residual(y, a, ERROR)
        chi2 = float(np.sum(r*r))
        te, tm = np.sqrt(np.mean(r*r, axis=(1, 2)))
        err = abs(np.sqrt(chi2/r.size)-fit.wrms)
        assert err < 1.e-12
        key = f"reported_{name}_{rid}"
        arrays[key+"__log_rho"] = fit.m.reshape(engine.shape)
        arrays[key+"__predicted"] = y
        arrays[key+"__trace"] = t
        runs.append(dict(run_id=rid, phase=phase, init_label=label,
                         constraint=fpd.CASES[case], steps=n, stop_reason=fit.reason,
                         final_pg=t[-1, 3], final_j=fit.objective, final_wrms=fit.wrms,
                         final_chi2=chi2, wrms_te=te, wrms_tm=tm,
                         bottleneck_ohm_m=path, replay_abs_wrms_error=err,
                         runtime_s=elapsed, npz_key=key))
        fits[rid] = fit
        if not case:
            print(f" {n}/{fit.objective:.5f}", end="", flush=True)
        return rid

    def constrained(parent, suffix, phase, label):
        # Reuse only an actual paired refit from this same free endpoint.
        if parent not in pairs:
            pairs[parent] = tuple(run(SHORT[c]+"_"+suffix, phase, label, c,
                                      fits[parent]) for c in (1, 2))
        return pairs[parent]

    def objective(rid):
        return fits[rid].objective

    initial = [run("free_"+label, "multistart_free", label, 0, start)
               for label, start in zip(STARTS, starts)]
    best = min(initial, key=objective)
    rounds, parents = 0, [best]
    conn, disconn = constrained(best, "r0", "final_constrained", "best_free")
    while rounds < 3 and min(objective(conn), objective(disconn)) < objective(best)-J_TOL:
        rounds += 1
        lower = min((conn, disconn), key=objective)
        side = "conn" if lower == conn else "disconn"
        released = run(f"closure_free_r{rounds}_from_{side}", "closure_free",
                       "closure_from_"+side, 0, fits[lower])
        if objective(released) < objective(best):
            best = released
            parents.append(best)
            conn, disconn = constrained(best, f"r{rounds}", "final_constrained", "best_free")

    # Audit all four starts (including any within the 1e-4 distinctness cutoff).
    # The original winner retains its own pair even after closure changes best.
    gap = objective(best)-min(objective(conn), objective(disconn))
    audit = []
    print(f" | closure={rounds}, paired audits:", end="", flush=True)
    for label, parent in zip(STARTS, initial):
        c, d = constrained(parent, "from_"+label, "start_constrained_check", label)
        audit.append(dict(init_label=label, free_j=objective(parent),
                          free_wrms=fits[parent].wrms, conn_j=objective(c),
                          conn_wrms=fits[c].wrms, disconn_j=objective(d),
                          disconn_wrms=fits[d].wrms,
                          delta_wrms=fits[d].wrms-fits[c].wrms))
        print(f" {audit[-1]['delta_wrms']:+.6f}", end="", flush=True)
    selected = [fits[rid] for rid in (best, conn, disconn)]
    metrics = fpd.gate_metrics([fit.y for fit in selected], a, ERROR)
    yf = np.stack([fine.forward(fit.m, pool=pool)[0] for fit in selected])
    assert np.isfinite(yf).all()
    refined = fpd.gate_metrics(yf, a, ERROR)
    print(f" | doubled grid: {refined['verdict']}", flush=True)
    notes = ("Wave 4 masks locked. Each free start has its own paired check; "
             "delta WRMS = disconnected - connected. Parents of final_constrained "
             "pairs by round: " + ", ".join(parents) +
             ". Level 2 doubles TE modes and TM subdivisions without refitting. "
             "Stability is not stationarity; J consistency is not global optimality.")
    return dict(error_model=fpd.ERRORS[ERROR], error_idx=ERROR, regularizer=name,
                reg_idx=reg, wave4_baseline=old, runs=runs,
                selected_best_free_run_id=best, selected_conn_run_id=conn,
                selected_disconn_run_id=disconn, closure_rounds=rounds,
                j_free_le_min_constrained=bool(gap <= J_TOL),
                j_free_minus_min_constrained=gap, gate_metrics=metrics,
                refined_check={"refined_"+k: refined[k] for k in REFINED},
                per_start_sign_audit=audit, notes=notes)


def verify(report, arrays, a, engine, masks):
    """Read both deliverables from disk and check every run, not just winners."""
    data = json.loads(JSON.read_text(encoding="utf-8"))
    assert data == report
    json.dumps(data, allow_nan=False)
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == ARCHIVE_SHA
    with np.load(ARCHIVE, allow_pickle=False) as src:
        for k, mask in masks.items():
            np.testing.assert_array_equal(src[k], mask)
    keys = set()
    assert [g["reg_idx"] for g in data["groups"]] == [0, 1]
    with np.load(NPZ, allow_pickle=False) as z:
        for g in data["groups"]:
            reg = g["reg_idx"]
            rows = {r["run_id"]: r for r in g["runs"]}
            assert len(rows) == len(g["runs"])
            assert [s["init_label"] for s in g["per_start_sign_audit"]] == list(STARTS)
            for r in rows.values():
                key = r["npz_key"]
                assert key not in keys
                keys.add(key)
                model, y, t = [z[key+"__"+k] for k in ("log_rho", "predicted", "trace")]
                for k, v in zip(("log_rho", "predicted", "trace"), (model, y, t)):
                    assert v.dtype == np.float64 and np.isfinite(v).all()
                    np.testing.assert_array_equal(v, arrays[key+"__"+k])
                assert model.shape == (15, 26) and y.shape == (2, 20, 8, 2)
                check_trace(t, r["steps"], r["stop_reason"], MAX_STEPS)
                np.testing.assert_array_equal(t[-1, 1:4],
                    [r["final_wrms"], r["final_j"], r["final_pg"]])
                case = fpd.CASES.index(r["constraint"])
                m = model.ravel()
                bounds = fpd.bounds_for(engine, masks, case)
                assert check_model(m, masks, bounds, case) == r["bottleneck_ohm_m"]
                res = fpd.residual(y, a, ERROR)
                ss = float(np.sum(res*res))
                assert ss == r["final_chi2"]
                err = abs(np.sqrt(ss/res.size)-r["final_wrms"])
                assert err == r["replay_abs_wrms_error"] and err < 1.e-12
                d = engine.D@(m-np.log(fpd.HOST))
                j = ss/fpd.weight_scale(a, ERROR)+fpd.LAMBDA*fpd.regularizer(d, bool(reg))
                np.testing.assert_allclose(j, r["final_j"], rtol=1.e-12)
            trio = [rows[g["selected_"+k+"_run_id"]] for k in ("best_free", "conn", "disconn")]
            assert tuple(r["constraint"] for r in trio) == fpd.CASES
            assert trio[0]["final_j"] == min(r["final_j"] for r in rows.values()
                                            if r["constraint"] == "free")
            gap = trio[0]["final_j"]-min(r["final_j"] for r in trio[1:])
            assert gap == g["j_free_minus_min_constrained"]
            assert (gap <= J_TOL) == g["j_free_le_min_constrained"]
            assert gap <= J_TOL or g["closure_rounds"] == 3
            pred = [z[r["npz_key"]+"__predicted"] for r in trio]
            assert fpd.gate_metrics(pred, a, ERROR) == g["gate_metrics"]
        assert set(z.files) == set(arrays) and len(z.files) == 3*len(keys)
    return data["groups"]


def summary(groups):
    codes = {"stationary": "PG", "stable_objective_and_wrms": "stable",
             "iteration_limit": "limit"}
    rows = [f"{g['regularizer']:7} {r['run_id']:38} {r['steps']:3} "
            f"{codes[r['stop_reason']]:6} {r['final_pg']:9.3g} "
            f"{r['final_j']:13.6f} {r['final_wrms']:11.7f}"
            for g in groups for r in g["runs"]]
    columns = 1 if len(rows) <= 28 else 2
    header = f"{'Reg':7} {'Run':38} {'n':>3} {'Stop':6} {'PG':>9} {'J':>13} {'WRMS':>11}"
    print(" | ".join([header]*columns))
    for i in range(0, len(rows), columns):
        print(" | ".join(rows[i:i+columns]))
    for g in groups:
        metrics = g["gate_metrics"]
        print(f"{g['regularizer']}: {g['selected_best_free_run_id']} "
              f"J gap={g['j_free_minus_min_constrained']:+.7f} "
              f"delta_WRMS={metrics['delta_wrms']:+.8f} "
              f"fine={g['refined_check']['refined_delta_wrms']:+.8f} {metrics['verdict']}")
    maximum = max(r["replay_abs_wrms_error"] for g in groups for r in g["runs"])
    print(f"Verified JSON + NPZ: {len(rows)} complete trajectories, max replay error {maximum:.3g}.")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O; this experiment requires assertions.")
    a, engine, masks, saved = inputs()
    fine = fpd.ProfileEngine(engine.sites, engine.periods, level=2)
    assert fine.modes == 2*engine.modes and fine.ids.shape == tuple(2*n for n in engine.ids.shape)
    arrays = {}
    report = dict(shard="reported", command="python -B wave5/run_uma_reported.py",
                  environment=dict(python=platform.python_version(), numpy=np.__version__,
                                   scipy=scipy.__version__),
                  config={"max_steps": MAX_STEPS, "step_tol": fpd.STEP_TOL, "pg_tol": PG_TOL,
                          "lambda": fpd.LAMBDA, "tv_eps": fpd.TV_EPS,
                          "j_consistency_tol": J_TOL, "masks_source": SOURCE}, groups=[])
    with ThreadPoolExecutor(max_workers=3) as pool:
        for reg in range(2):
            report["groups"].append(group(reg, a, engine, fine, masks, saved, pool, arrays))
    encoded = json.dumps(report, default=fpd.as_json, allow_nan=False, indent=2)
    np.savez_compressed(NPZ, **arrays)
    JSON.write_text(encoded+"\n", encoding="utf-8")
    summary(verify(report, arrays, a, engine, masks))


if __name__ == "__main__":
    main()
