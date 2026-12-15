"""Wave 5 Umatilla, 5% floor. Run from the workspace root with python -B.

The Wave 4 target and all input data are read-only. Use the reference solver
directly, never its target-selecting batch fit or batch audit.
"""
import os
import sys

sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"

import hashlib
import io
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
STANDALONE = (HERE.parent / "field_profile_demo.py").is_file()
REPO = HERE.parent if STANDALONE else (HERE.parent.parent / "MT-connectivity-GJI")
SHARDS = (HERE / "shards") if STANDALONE else HERE
sys.path.insert(0, str(REPO))
import field_profile_demo as fpd

JSON_PATH = SHARDS / "uma_5pct.json"
NPZ_PATH = SHARDS / "uma_5pct.npz"
ARCHIVE_SHA = "802f2aeb64a65c3a7e8d6824f9cbd8f36a08cc2f840839951defdc44d957d7ec"
ERR, CAP, PG_TOL, GAP_TOL = 1, 240, 1.e-5, 1.e-6
SHORT = ("free", "conn", "disconn")
LABELS = ("halfspace_100", "wave4_free", "wave4_conn_unconstrained",
          "wave4_disconn_unconstrained")
FINE_KEYS = ("wrms_free", "wrms_conn", "wrms_disconn", "delta_wrms",
             "delta_chi2", "verdict")
SELECTED = ("selected_best_free_run_id", "selected_conn_run_id", "selected_disconn_run_id")
require = fpd.require


def fixed_inputs():
    """Repeat the reference data/grid checks but read, never reselect, the ROI."""
    require(fpd.MODELS.resolve() == REPO / "data" / "umatilla_profile_models.npz",
            "Unexpected reference archive")
    require(hashlib.sha256(fpd.MODELS.read_bytes()).hexdigest() == ARCHIVE_SHA,
            "Wave 4 archive changed")
    require((fpd.HOST, fpd.LAMBDA, fpd.TV_EPS, fpd.STEP_TOL) ==
            (100., 4., .05, 1.e-5), "Reference solver constants changed")
    a, geo, _ = fpd.observations()
    engine = fpd.ProfileEngine(a["stations_km"], a["periods_s"])
    require(engine.shape == (15, 26) and geo["n_data"] == 600 and
            a["observation"].shape == (2, 20, 8, 2), "Unexpected data dimensions")
    with np.load(fpd.MODELS, allow_pickle=False) as old:
        for k, v in a.items():
            if np.issubdtype(np.asarray(v).dtype, np.number):
                np.testing.assert_allclose(old[k], v, rtol=1.e-12, atol=1.e-11)
            else:
                np.testing.assert_array_equal(old[k], v)
        for k, v in (("x_edges_km", engine.X), ("z_edges_km", engine.Z),
                     ("tm_x_edges_km", engine.x), ("tm_z_edges_km", engine.z),
                     ("te_modes", engine.modes), ("trace_columns", fpd.TRACE),
                     ("hypotheses", fpd.CASES), ("regularizers", fpd.PENALTIES),
                     ("error_models", fpd.ERRORS), ("mode_names", ["TE", "TM"])):
            np.testing.assert_array_equal(old[k], v)
        masks = {k: old[k].copy() for k in ("roi", "anchors", "link", "barrier")}
        for m, count in zip(masks.values(), (39, 2, 13, 3)):
            require(m.shape == engine.shape and m.dtype == bool and m.sum() == count,
                    "Unexpected archived target mask")
            m.setflags(write=False)
        saved = {k: old[k][ERR].copy() for k in
                 ("log_rho", "predicted", "steps", "trace", "stop_reason")}
    return a, engine, masks, saved


def check_trace(t, steps, reason, cap):
    """Check the first eligible stop, including the original precedence at the cap."""
    require(t.dtype == np.float64 and t.shape == (steps+1, 9) and steps <= cap
            and np.isfinite(t).all(), "Trace type, length or finiteness")
    np.testing.assert_array_equal(t[:, 0], np.arange(steps+1))
    require(np.all(np.diff(t[:, 2]) < 0.) and np.all(t[-1, 4:] == 0.),
            "Non-decreasing objective or invalid terminal row")
    tiny = 0
    for i, row in enumerate(t):
        if i:
            stable = ((t[i-1, 2]-row[2])/t[i-1, 2] < fpd.STEP_TOL and
                      abs(row[1]/t[i-1, 1]-1.) < fpd.STEP_TOL)
            tiny = tiny+1 if stable else 0
        if row[3] < PG_TOL or tiny >= 2 or i == cap:
            expected = ("stationary" if row[3] < PG_TOL else
                        "stable_objective_and_wrms" if tiny >= 2 else "iteration_limit")
            require(i == steps and reason == expected, "Wrong first stop or reason")
            return
    raise ValueError("Truncated trace: no valid stopping condition")


def endpoint(engine, a, sharp, m, y, jac, bounds):
    """Reconstruct invert's normalized J and projected half-gradient exactly."""
    mask = a["mask"]
    scale = fpd.weight_scale(a, ERR)
    sigma = a["sigma"][ERR][:, mask, :]*np.sqrt(scale)
    r = ((y[:, mask, :]-a["observation"][:, mask, :])/sigma).ravel()
    A = (jac[:, mask, :, :]/sigma[..., None]).reshape(-1, engine.p)
    d = engine.D@(m-np.log(fpd.HOST))
    wrms = float(np.sqrt(scale*(r@r)/len(r)))
    obj = r@r + fpd.LAMBDA*fpd.regularizer(d, sharp)
    grad = A.T@r + fpd.LAMBDA*(engine.D.T@(d/np.hypot(d, fpd.TV_EPS) if sharp else d))
    lo, hi = bounds
    require(np.all((m >= lo-1.e-11) & (m <= hi+1.e-11)), "Infeasible endpoint")
    pg = np.max(abs(m-np.clip(m-grad, lo, hi)))
    return wrms, float(obj), float(pg)


def baseline(engine, a, masks, saved, reg, pool):
    """Original constrained projections for Wave 4; no path bounds at restart."""
    out, starts = {}, [np.full(engine.p, np.log(100.))]
    for c, suffix in enumerate(SHORT):
        idx = reg, c
        m = saved["log_rho"][idx].ravel()
        n = int(saved["steps"][idx])
        t = saved["trace"][idx][:n+1]
        reason = str(saved["stop_reason"][idx])
        check_trace(t, n, reason, 60)
        y, jac = engine.forward(m, True, pool=pool)
        np.testing.assert_allclose(y, saved["predicted"][idx], rtol=0., atol=1.e-10)
        w, j, pg = endpoint(engine, a, bool(reg), m, y, jac,
                            fpd.bounds_for(engine, masks, c))
        np.testing.assert_allclose([w, j, pg], t[-1, 1:4], rtol=1.e-10, atol=1.e-9)
        for key, value in (("wrms", w), ("j", j), ("steps", n), ("stop", reason), ("pg", pg)):
            out[key+"_"+suffix] = value
        # The reference solver reuses these fields but resets damping, tiny and secants.
        starts.append(fpd.Fit(m, y, jac, w, j, []))
    out["delta_wrms"] = out["wrms_disconn"]-out["wrms_conn"]
    return out, starts


def replay(engine, a, masks, reg, case, m, y, t, reason, pool):
    """Use the per-fit checker, not the batch audit that infers a new target."""
    idx = ERR, reg, case
    saved = {k: {idx: value} for k, value in (
        ("log_rho", m), ("predicted", y), ("trace", t),
        ("steps", len(t)-1), ("stop_reason", reason))}
    pred, detail = fpd.check_model(engine, a, saved, masks, idx, pool)
    require(detail["abs_wrms_replay_error"] < 1.e-12, "WRMS replay failed")
    te, tm = np.sqrt(np.mean(fpd.residual(pred, a, ERR)**2, axis=(1, 2)))
    return pred, dict(final_chi2=detail["chi2"], wrms_te=te, wrms_tm=tm,
                      bottleneck_ohm_m=detail["bottleneck_ohm_m"],
                      replay_abs_wrms_error=detail["abs_wrms_replay_error"])


def sign_row(label, free, conn, disconn):
    return dict(init_label=label, free_j=free.objective, free_wrms=free.wrms,
                conn_j=conn.objective, conn_wrms=conn.wrms,
                disconn_j=disconn.objective, disconn_wrms=disconn.wrms,
                delta_wrms=disconn.wrms-conn.wrms)


def refined_check(fine, a, models, pool):
    # No re-inversion: the same physical models, twice the modes and FV subdivisions.
    yf = np.stack([fine.forward(m, pool=pool)[0] for m in models])
    gm = fpd.gate_metrics(yf, a, ERR)
    return {"refined_"+k: gm[k] for k in FINE_KEYS}


def solve_group(reg, a, engine, fine, masks, saved, pool, arrays):
    name = fpd.PENALTIES[reg]
    old, starts = baseline(engine, a, masks, saved, reg, pool)
    runs, fits, predictions = [], {}, {}

    def run(rid, phase, label, case, start):
        prefix = f"uma_5pct_{name}_{rid}"
        require(rid not in fits and prefix+"__trace" not in arrays, "Duplicate run")
        bounds = (fpd.physical_bounds(engine) if case == 0 else
                  fpd.bounds_for(engine, masks, case))
        then = time.perf_counter()
        fit = fpd.invert(engine, a, ERR, bool(reg), bounds, start, pool, max_steps=CAP)
        seconds = time.perf_counter()-then
        t = np.asarray([[row.get(k, 0.) for k in fpd.TRACE] for row in fit.trace],
                       dtype=np.float64)
        steps = len(fit.trace)-1
        check_trace(t, steps, fit.reason, CAP)
        w, j, pg = endpoint(engine, a, bool(reg), fit.m, fit.y, fit.jac, bounds)
        np.testing.assert_allclose([w, j, pg], t[-1, 1:4], rtol=1.e-13, atol=1.e-12)
        # Verify lineage independently of the run label using the clipped initial
        # roughness and the initial unnormalized data misfit from the trace.
        m0 = np.clip(start.m if isinstance(start, fpd.Fit) else start, *bounds)
        d0 = engine.D@(m0-np.log(fpd.HOST))
        j0 = (4*a["mask"].sum()*t[0, 1]**2/fpd.weight_scale(a, ERR) +
              fpd.LAMBDA*fpd.regularizer(d0, bool(reg)))
        np.testing.assert_allclose(j0, t[0, 2], rtol=1.e-12, atol=1.e-9)
        model = fit.m.reshape(engine.shape)
        pred, detail = replay(engine, a, masks, reg, case, model, fit.y, t, fit.reason, pool)
        fits[rid], predictions[rid] = fit, pred
        arrays[prefix+"__log_rho"] = model
        arrays[prefix+"__predicted"] = fit.y
        arrays[prefix+"__trace"] = t
        runs.append(dict(run_id=rid, phase=phase, init_label=label,
                         constraint=fpd.CASES[case], steps=steps, stop_reason=fit.reason,
                         final_pg=pg, final_j=j, final_wrms=w, **detail,
                         runtime_s=seconds, npz_key=prefix))
        return rid

    def pair(parent, suffix, phase, label):
        return tuple(run(SHORT[c]+"_"+suffix, phase, label, c, fits[parent]) for c in (1, 2))

    def score(rid):
        return fits[rid].objective

    def gap():
        return float(score(best)-min(map(score, final_pair)))

    free = {label: run("free_"+label, "multistart_free", label, 0, start)
            for label, start in zip(LABELS, starts)}
    best = min(free.values(), key=score)  # each run passed its bounds check
    print(f"{name}: four feasible starts, best {best}, J={score(best):.9f}", flush=True)
    final_pair = pair(best, "best_free", "final_constrained", "best_free")
    paired = {best: final_pair}
    rounds = 0
    while rounds < 3 and gap() > GAP_TOL:
        rounds += 1
        lower = min(final_pair, key=score)
        source = "conn" if lower == final_pair[0] else "disconn"
        released = run(f"closure_free_{rounds}_from_{source}", "closure_free",
                       "closure_from_"+source, 0, fits[lower])
        if score(released) < score(best):
            best = released
            final_pair = pair(best, f"best_free_r{rounds}", "final_constrained", "best_free")
            paired[best] = final_pair

    # Audit every original start, even if two objectives differ by <= 1e-4.
    # Keep a superseded winning pair with its own parent if closure replaced it.
    audit = []
    for label, parent in free.items():
        if parent not in paired:
            paired[parent] = pair(parent, "from_"+label, "start_constrained_check", label)
        c, d = paired[parent]
        audit.append(sign_row(label, fits[parent], fits[c], fits[d]))
    selected = (best, *final_pair)
    metrics = fpd.gate_metrics([predictions[k] for k in selected], a, ERR)
    refined = refined_check(fine, a, [fits[k].m.reshape(engine.shape) for k in selected], pool)
    deltas = [row["delta_wrms"] for row in audit]
    same_sign = len(set(np.sign(deltas))) == 1
    spread = np.ptp([row["free_j"] for row in audit])
    notes = (f"Frozen Wave 4 masks. All four initial free endpoints paired; "
             f"free J range width {spread:.12g} (distinct threshold 1e-4). "
             f"Disconnected minus connected WRMS sign "
             f"{'stable' if same_sign else 'not stable'} across starts. "
             f"Doubled-grid forward only; J consistency is not a global optimum test.")
    print(f"{name}: {len(runs)} trajectories, closure={rounds}, "
          f"J gap={gap():+.9g}, {metrics['verdict']}", flush=True)
    return dict(error_model=fpd.ERRORS[ERR], error_idx=ERR, regularizer=name, reg_idx=reg,
                wave4_baseline=old, runs=runs, **dict(zip(SELECTED, selected)),
                closure_rounds=rounds, j_free_le_min_constrained=gap() <= GAP_TOL,
                j_free_minus_min_constrained=gap(), gate_metrics=metrics,
                refined_check=refined, per_start_sign_audit=audit, notes=notes)


def validate(doc, data, a, engine, masks):
    """Validate reloaded data, rather than just the solver's in-memory objects."""
    require(doc["shard"] == "5pct" and len(doc["groups"]) == 2, "Wrong shard")
    keys = set()
    for reg, group in enumerate(doc["groups"]):
        require((group["reg_idx"], group["regularizer"], group["error_idx"],
                 group["error_model"]) == (reg, fpd.PENALTIES[reg], 1, "5pct"), "Wrong group")
        runs = {r["run_id"]: r for r in group["runs"]}
        require(len(runs) == len(group["runs"]), "Duplicate run_id")
        for r in runs.values():
            key = r["npz_key"]
            for suffix, shape in (("log_rho", (15, 26)), ("predicted", (2, 20, 8, 2)),
                                  ("trace", (r["steps"]+1, 9))):
                k = key+"__"+suffix
                require(k not in keys, "Repeated NPZ key")
                keys.add(k)
                arr = data[k]
                require(arr.dtype == np.float64 and arr.shape == shape and
                        np.isfinite(arr).all(), "Invalid NPZ array: "+k)
            t, m, y = (data[key+"__"+s] for s in ("trace", "log_rho", "predicted"))
            check_trace(t, r["steps"], r["stop_reason"], CAP)
            np.testing.assert_array_equal(t[-1, 1:4], [r["final_wrms"], r["final_j"], r["final_pg"]])
            require(0. <= r["replay_abs_wrms_error"] < 1.e-12, "Replay error")
            lo, hi = fpd.bounds_for(engine, masks, fpd.CASES.index(r["constraint"]))
            require(np.all((m.ravel() >= lo-1.e-11) & (m.ravel() <= hi+1.e-11)), "Bounds")
            np.testing.assert_equal(fpd.bottleneck(m, masks), r["bottleneck_ohm_m"])
            res = fpd.residual(y, a, ERR)
            chi2 = float(np.sum(res**2))
            require(abs(np.sqrt(chi2/res.size)-r["final_wrms"]) < 1.e-12, "Saved WRMS")
            np.testing.assert_allclose([chi2, *np.sqrt(np.mean(res**2, axis=(1, 2)))],
                                       [r["final_chi2"], r["wrms_te"], r["wrms_tm"]], rtol=1.e-12)
            d = engine.D@(m.ravel()-np.log(fpd.HOST))
            j = chi2/fpd.weight_scale(a, ERR)+fpd.LAMBDA*fpd.regularizer(d, bool(reg))
            np.testing.assert_allclose(j, r["final_j"], rtol=1.e-12)
        winners = [runs[group[k]] for k in SELECTED]
        require(tuple(r["constraint"] for r in winners) == fpd.CASES, "Misordered winners")
        f, c, d = (r["final_j"] for r in winners)
        require(f == min(r["final_j"] for r in runs.values() if r["constraint"] == "free"),
                "Wrong free selection")
        gap = f-min(c, d)
        require(group["j_free_minus_min_constrained"] == gap and
                group["j_free_le_min_constrained"] == (gap <= GAP_TOL), "Wrong J gap")
        require(group["closure_rounds"] == sum(r["phase"] == "closure_free"
                for r in runs.values()) <= 3, "Wrong closure count")
        require([row["init_label"] for row in group["per_start_sign_audit"]] == list(LABELS),
                "Missing paired start")
        pred = [data[r["npz_key"]+"__predicted"] for r in winners]
        require(group["gate_metrics"] == fpd.gate_metrics(pred, a, ERR), "Gate mismatch")
    require(set(data.keys()) == keys, "Missing or extraneous arrays")
    json.dumps(doc, allow_nan=False, default=fpd.as_json)


def summary(doc):
    rows = []
    for group in doc["groups"]:
        chosen = {group[x] for x in SELECTED}
        for r in group["runs"]:
            mark = "*" if r["run_id"] in chosen else " "
            rows.append(f"{group['regularizer']:7} {mark}{r['run_id']:39} {r['steps']:3d} "
                        f"{r['stop_reason']:25} {r['final_pg']:9.4g} {r['final_j']:14.7f} "
                        f"{r['final_wrms']:11.8f} {r['replay_abs_wrms_error']:.2e}")
    print("Reg     *selected run                             n stop                         PG"
          "              J        WRMS replay")
    width = 1 if len(rows) <= 27 else 2
    for k in range(0, len(rows), width):
        print("  |  ".join(rows[k:k+width]))
    print(f"Reopened JSON and NPZ: {len(rows)} runs, {3*len(rows)} finite float64 arrays; "
          "all full traces and WRMS replays verified.")


def main():
    a, engine, masks, saved = fixed_inputs()
    fine = fpd.ProfileEngine(engine.sites, engine.periods, level=2)
    config = {"max_steps": CAP, "step_tol": fpd.STEP_TOL, "pg_tol": PG_TOL,
              "lambda": fpd.LAMBDA, "tv_eps": fpd.TV_EPS, "j_consistency_tol": GAP_TOL,
              "masks_source": fpd.MODELS.relative_to(REPO).as_posix()}
    env = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    doc = dict(shard="5pct", command="python -B wave5/run_uma_5pct.py",
               environment=env, config=config, groups=[])
    arrays = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for reg in (0, 1):
            doc["groups"].append(solve_group(reg, a, engine, fine, masks, saved, pool, arrays))
    validate(doc, arrays, a, engine, masks)
    payload = json.dumps(doc, indent=2, allow_nan=False, default=fpd.as_json)+"\n"
    with io.BytesIO() as stream:
        np.savez_compressed(stream, **arrays)
        NPZ_PATH.write_bytes(stream.getvalue())
    JSON_PATH.write_text(payload, encoding="utf-8", newline="\n")
    reopened = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    require(reopened == json.loads(payload), "JSON round-trip mismatch")
    with np.load(NPZ_PATH, allow_pickle=False) as disk:
        for key, arr in arrays.items():
            np.testing.assert_array_equal(disk[key], arr)
        validate(reopened, disk, a, engine, masks)
    require(hashlib.sha256(fpd.MODELS.read_bytes()).hexdigest() == ARCHIVE_SHA,
            "Source NPZ changed while running")
    summary(reopened)


if __name__ == "__main__":
    main()
