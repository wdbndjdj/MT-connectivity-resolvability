"""Umatilla 10% L2: frozen Wave 4 target, paired starts, bound releases and replay.

Run from the project root: python -B wave5/run_uma_10pct_L2.py
Add --verify to replay the saved shard without running any inversions or writing files.
"""
import os
import sys

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
STANDALONE = (HERE.parent / "field_profile_demo.py").is_file()
REPO = HERE.parent if STANDALONE else (HERE.parents[1] / "MT-connectivity-GJI")
SHARDS = (HERE / "shards") if STANDALONE else HERE
sys.path.insert(0, str(REPO))
import field_profile_demo as fpd


TAG = "10pct_L2"
OUT = SHARDS / ("uma_" + TAG)
REPORT, ARCHIVE = OUT.with_suffix(".json"), OUT.with_suffix(".npz")
COMMAND = "python -B wave5/run_uma_10pct_L2.py"
ERR, REG = 2, 0
MAX_STEPS, MAX_ROUNDS = 240, 4
PG_TOL, J_TOL = 1.e-5, 1.e-6
SHORT = ("free", "conn", "disconn")
STARTS = ("halfspace_100", "wave4_free", "wave4_conn_unconstrained",
          "wave4_disconn_unconstrained")
SELECTED = ("selected_best_free_run_id", "selected_conn_run_id", "selected_disconn_run_id")
FINE_KEYS = ("wrms_free", "wrms_conn", "wrms_disconn", "delta_wrms", "delta_chi2", "verdict")
MASKS = ("roi", "anchors", "link", "barrier")
W4_SHA256 = "802f2aeb64a65c3a7e8d6824f9cbd8f36a08cc2f840839951defdc44d957d7ec"
CONFIG = dict(max_steps=MAX_STEPS, step_tol=fpd.STEP_TOL, pg_tol=PG_TOL,
              **{"lambda": fpd.LAMBDA}, tv_eps=fpd.TV_EPS, j_consistency_tol=J_TOL,
              masks_source="data/umatilla_profile_models.npz")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def relative_changes(t):
    return -np.diff(t[:, 2]) / t[:-1, 2], abs(t[1:, 1] / t[:-1, 1] - 1.)


def check_trace(t, n, reason, cap):
    check(t.shape == (n + 1, 9) and 0 <= n <= cap, "Trace length or cap mismatch")
    check(t.dtype == np.float64 and np.isfinite(t).all(), "Invalid trace")
    np.testing.assert_array_equal(t[:, 0], np.arange(n + 1))
    check(np.all(np.diff(t[:, 2]) < 0.), "Non-descending objective")
    check(np.all(t[-1, 4:] == 0.), "Terminal row has outgoing step controls")
    dj, dw = relative_changes(t)
    tiny = (dj < fpd.STEP_TOL) & (dw < fpd.STEP_TOL)
    plateau = np.zeros(n + 1, dtype=bool)
    plateau[2:] = tiny[1:] & tiny[:-1]
    stationary = t[:, 3] < PG_TOL
    check(not np.any((stationary | plateau)[:-1]), "Continued after a stop criterion")
    expected = ("stationary" if stationary[-1] else "stable_objective_and_wrms"
                if plateau[-1] else "iteration_limit" if n == cap else None)
    check(reason == expected, f"Stop mismatch: {reason} vs {expected}")


def input_data():
    check(fpd.MODELS.resolve() == REPO / CONFIG["masks_source"], "Unexpected source")
    check(hashlib.sha256(fpd.MODELS.read_bytes()).hexdigest() == W4_SHA256, "Wave 4 NPZ changed")
    check((fpd.ERRORS[ERR], fpd.PENALTIES[REG]) == ("10pct", "L2"), "Error/penalty index")
    check((fpd.STEP_TOL, fpd.LAMBDA, fpd.TV_EPS, fpd.HOST) == (1.e-5, 4., .05, 100.),
          "Solver parameters changed")
    a, _, _ = fpd.observations()
    engine = fpd.ProfileEngine(a["stations_km"], a["periods_s"])
    with np.load(fpd.MODELS, allow_pickle=False) as archive:
        w4 = dict(archive)
    for key, value in a.items():
        if np.issubdtype(np.asarray(value).dtype, np.number):
            np.testing.assert_allclose(w4[key], value, rtol=1.e-12, atol=1.e-11)
        else:
            np.testing.assert_array_equal(w4[key], value)
    grid = dict(x_edges_km=engine.X, z_edges_km=engine.Z, tm_x_edges_km=engine.x,
                tm_z_edges_km=engine.z, te_modes=engine.modes, regularizers=fpd.PENALTIES,
                hypotheses=fpd.CASES, error_models=fpd.ERRORS, trace_columns=fpd.TRACE)
    for key, value in grid.items():
        np.testing.assert_array_equal(w4[key], value)
    check(engine.shape == (15, 26) and a["mask"].sum() == 150, "Wrong grid or data mask")
    # Neither fit_all nor audit is used: both would select the target anew.
    masks = {key: w4[key] for key in MASKS}
    for mask in masks.values():
        check(mask.dtype == bool and mask.shape == engine.shape, "Invalid target mask")
        mask.setflags(write=False)
    return a, engine, masks, w4


def audit_row(label, rows):
    row = dict(init_label=label)
    for name, r in zip(SHORT, rows):
        row[name + "_j"] = r["final_j"]
        row[name + "_wrms"] = r["final_wrms"]
    row["delta_wrms"] = row["disconn_wrms"] - row["conn_wrms"]
    return row


def diagnostic(run, t, gap):
    dj, dw = relative_changes(t[-3:])
    fmt = lambda pair: "/".join(f"{x:.7g}" for x in pair)
    return (f"Plateau diagnostic ({run['run_id']}): free-minus-min J={gap:+.12g}; "
            f"last two accepted steps tau={fmt(t[-3:-1, 4])}, rejections={fmt(t[-3:-1, 6])}, "
            f"relative J decreases={fmt(dj)}, absolute relative WRMS changes={fmt(dw)}. "
            f"Both changes were below 1e-5 twice, not PG stationarity (PG={t[-1, 3]:.8g}). "
            + ("A lower feasible J demonstrates premature plateau stopping. " if gap > 0 else
               "No lower J was found in this pair. ")
            + "Damping affects increments, not J; the trace does not isolate tau as a cause.")


class Experiment:
    def __init__(self, pool):
        self.pool = pool
        self.a, self.engine, self.masks, self.w4 = input_data()
        self.bounds = [fpd.physical_bounds(self.engine)] + [
            fpd.bounds_for(self.engine, self.masks, c) for c in (1, 2)]
        self.scale = fpd.weight_scale(self.a, ERR)
        self.arrays, self.rows, self.notes = {}, {}, []

    def gradient_check(self, m, y, jac, c, pg):
        # Same projected half-gradient as invert, not the gradient of raw chi-square.
        mask = self.a["mask"]
        sig = self.a["sigma"][ERR][:, mask, :] * np.sqrt(self.scale)
        r = ((y[:, mask, :] - self.a["observation"][:, mask, :]) / sig).ravel()
        jac = (jac[:, mask, :, :] / sig[..., None]).reshape(-1, self.engine.p)
        d = self.engine.D @ (m - np.log(fpd.HOST))
        grad = jac.T @ r + fpd.LAMBDA * (self.engine.D.T @ d)
        actual = np.max(abs(m - np.clip(m - grad, *self.bounds[c])))
        np.testing.assert_allclose(actual, pg, rtol=1.e-9, atol=1.e-8)

    def baseline(self):
        out = {}
        for c, name in enumerate(SHORT):
            idx = (ERR, REG, c)
            y, detail = fpd.check_model(self.engine, self.a, self.w4, self.masks, idx, self.pool)
            check(detail["abs_wrms_replay_error"] < 1.e-12, "Wave 4 replay")
            n = detail["steps"]
            check_trace(self.w4["trace"][idx][:n+1], n, detail["stop"], 60)
            m = self.w4["log_rho"][idx].ravel()
            _, jac = self.engine.forward(m, True, pool=self.pool)
            self.gradient_check(m, y, jac, c, detail["projected_gradient"])
            for short, key in (("wrms", "wrms"), ("j", "normalized_objective"),
                               ("steps", "steps"), ("stop", "stop"), ("pg", "projected_gradient")):
                out[short + "_" + name] = detail[key]
        out["delta_wrms"] = out["wrms_disconn"] - out["wrms_conn"]
        gap = float(out["j_free"] - out["j_conn"])
        check(round(gap, 3) == 14.242 and out["steps_free"] == 60 and
              out["stop_free"] == "iteration_limit", "Unexpected baseline")
        self.notes.append(f"Wave 4 replay J_free - J_conn = {gap!r}.")
        print(f"Wave 4: J_free - J_conn = {gap!r}, free 60 iteration_limit", flush=True)
        return out

    def replay(self, m, pred, t, c):
        check(m.shape == (15, 26) and pred.shape == (2, 20, 8, 2), "Model/prediction shape")
        for v in (m, pred):
            check(v.dtype == np.float64 and np.isfinite(v).all(), "Nonfinite model or response")
        lo, hi = self.bounds[c]
        check(np.all((m.ravel() >= lo - 1.e-11) & (m.ravel() <= hi + 1.e-11)), "Bounds")
        path = fpd.bottleneck(m, self.masks)
        check((c != 1 or path <= 10. + 1.e-9) and (c != 2 or path >= 100. - 1.e-9),
              "Constrained path not realized")
        y = self.engine.forward(m, pool=self.pool)[0]
        check(np.max(abs(y - pred)) < 1.e-6, "Prediction replay")
        r = fpd.residual(y, self.a, ERR)
        check(r.size == 600 and np.isfinite(r).all(), "Invalid residual")
        chi2 = float(np.sum(r*r))
        err = abs(np.sqrt(chi2/r.size) - t[-1, 1])
        check(err < 1.e-12, f"WRMS replay error {err}")
        d = self.engine.D @ (m.ravel() - np.log(fpd.HOST))
        objective = chi2 / self.scale + fpd.LAMBDA * fpd.regularizer(d, bool(REG))
        np.testing.assert_allclose(objective, t[-1, 2], rtol=1.e-12, atol=1.e-9)
        te, tm = np.sqrt(np.mean(r**2, axis=(1, 2)))
        return y, dict(final_pg=t[-1, 3], final_j=t[-1, 2], final_wrms=t[-1, 1],
                       final_chi2=chi2, wrms_te=te, wrms_tm=tm, bottleneck_ohm_m=path,
                       replay_abs_wrms_error=err)

    def fit(self, run_id, phase, label, c, start):
        check(run_id not in self.rows, "Duplicate run ID")
        tic = time.perf_counter()
        fit = fpd.invert(self.engine, self.a, ERR, bool(REG), self.bounds[c], start,
                         self.pool, max_steps=MAX_STEPS, verbose=False)
        elapsed = time.perf_counter() - tic
        t = np.array([[row.get(k, 0.) for k in fpd.TRACE] for row in fit.trace], dtype=np.float64)
        n = len(fit.trace) - 1
        check_trace(t, n, fit.reason, MAX_STEPS)
        self.gradient_check(fit.m, fit.y, fit.jac, c, t[-1, 3])
        model = fit.m.reshape(self.engine.shape)
        _, metrics = self.replay(model, fit.y, t, c)
        self.rows[run_id] = dict(run_id=run_id, phase=phase, init_label=label,
                                 constraint=fpd.CASES[c], steps=n, stop_reason=fit.reason,
                                 **metrics, runtime_s=elapsed, npz_key=run_id)
        self.arrays[run_id + "__log_rho"] = model
        self.arrays[run_id + "__predicted"] = fit.y
        self.arrays[run_id + "__trace"] = t
        return fit

    def triple(self, label, start, closure=None):
        ids = tuple(k + "_" + label for k in SHORT)
        free = self.fit(ids[0], "closure_free" if closure else "multistart_free",
                        closure or label, 0, start)
        # Both constraints start from THIS free endpoint, never from each other.
        pair = [self.fit(ids[c], "start_constrained_check", label, c, free) for c in (1, 2)]
        fits = (free, *pair)
        audit = audit_row(label, [self.rows[i] for i in ids])
        print(f"{label:30s} steps={'/'.join(str(len(x.trace)-1) for x in fits):10s} "
              f"J_free={free.objective:.9f} D-C={audit['delta_wrms']:+.10f}", flush=True)
        return ids, fits, audit

    def solve(self):
        base = self.baseline()
        starts = [np.full(self.engine.p, np.log(100.))] + [
            self.w4["log_rho"][ERR, REG, c].ravel() for c in range(3)]
        triples = [self.triple(label, m) for label, m in zip(STARTS, starts)]
        audits = [item[2] for item in triples]
        ids, fits, _ = min(triples, key=lambda item: item[1][0].objective)
        self.notes.append("Each constrained pair starts from its own fitted free endpoint. "
                          "The selected pair is reused, not independently cherry-picked.")
        rounds = 0
        while True:
            c = min((1, 2), key=lambda k: fits[k].objective)
            gap = float(fits[0].objective - fits[c].objective)
            if fits[0].reason == "stable_objective_and_wrms":
                self.notes.append(diagnostic(self.rows[ids[0]], self.arrays[ids[0] + "__trace"], gap))
            if not fits[c].objective < fits[0].objective - J_TOL or rounds == MAX_ROUNDS:
                break
            rounds += 1
            label = f"closure_{rounds}_from_{SHORT[c]}"
            # A released feasible endpoint starts below the incumbent; invert only descends.
            newer, trial, _ = self.triple(label, fits[c], "closure_from_" + SHORT[c])
            check(trial[0].objective < fits[0].objective, "Release failed to improve free J")
            self.notes.append(f"Round {rounds}: released {ids[c]} (gap {gap:+.12g}); "
                              f"free J decreased by {fits[0].objective-trial[0].objective:.12g}.")
            ids, fits = newer, trial
        for run_id in ids[1:]:
            self.rows[run_id].update(phase="final_constrained", init_label="best_free")
        signs = {np.sign(row["delta_wrms"]) for row in audits}
        stability = "stable" if len(signs) == 1 else "unstable"
        self.notes.append(f"Disconnected minus connected WRMS sign is {stability} across four starts. "
                          "Objective ordering is a necessary check, not proof of a global optimum.")
        if gap > J_TOL:
            self.notes.append("Objective ordering remains unresolved after the release cap.")
        if any(row["stop_reason"] == "iteration_limit" for row in self.rows.values()):
            self.notes.append("Iteration-limited runs are not converged.")
        gate, refined = self.gates([self.arrays[i + "__log_rho"] for i in ids],
                                   [self.arrays[i + "__predicted"] for i in ids])
        if gate["gate1"] == "fail":
            self.notes.append("Absolute fit fails; connectivity is undetermined, not disproved.")
        group = dict(error_model=fpd.ERRORS[ERR], error_idx=ERR, regularizer=fpd.PENALTIES[REG],
                     reg_idx=REG, wave4_baseline=base, runs=list(self.rows.values()),
                     **dict(zip(SELECTED, ids)), closure_rounds=rounds,
                     j_free_le_min_constrained=gap <= J_TOL, j_free_minus_min_constrained=gap,
                     gate_metrics=gate, refined_check=refined, per_start_sign_audit=audits,
                     notes=" ".join(self.notes))
        result = dict(shard=TAG, command=COMMAND, environment=dict(python=platform.python_version(),
                      numpy=np.__version__, scipy=scipy.__version__), config=CONFIG, groups=[group])
        raw = json.dumps(result, default=fpd.as_json, allow_nan=False, indent=2) + "\n"
        np.savez_compressed(ARCHIVE, **self.arrays)
        REPORT.write_text(raw, encoding="utf-8")
        return json.loads(raw)

    def gates(self, models, predictions):
        gate = fpd.gate_metrics(predictions, self.a, ERR)
        fine = fpd.ProfileEngine(self.engine.sites, self.engine.periods, level=2)
        yf = np.stack([fine.forward(m, pool=self.pool)[0] for m in models])
        refined = fpd.gate_metrics(yf, self.a, ERR)
        return gate, {"refined_" + k: refined[k] for k in FINE_KEYS}

    def verify(self, expected=None):
        result = json.loads(REPORT.read_text(encoding="utf-8"))
        json.dumps(result, allow_nan=False)
        if expected is not None:
            check(result == expected, "JSON round trip")
        cfg = result["config"]
        check(result["shard"] == TAG and cfg.keys() == CONFIG.keys() and
              all((str(cfg[k]).endswith("data/umatilla_profile_models.npz") if k == "masks_source"
                   else cfg[k] == CONFIG[k]) for k in CONFIG), "Shard config")
        g, = result["groups"]
        if expected is None:
            check(self.baseline() == g["wave4_baseline"], "Baseline changed")
        rows = {r["run_id"]: r for r in g["runs"]}
        check(len(rows) == len(g["runs"]) == 3*(4 + g["closure_rounds"]), "Run count")
        check(0 <= g["closure_rounds"] <= MAX_ROUNDS, "Closure cap")
        ids = [g[k] for k in SELECTED]
        models, responses = {}, {}
        with np.load(ARCHIVE, allow_pickle=False) as z:
            keys = {r["npz_key"] + "__" + k for r in rows.values()
                    for k in ("log_rho", "predicted", "trace")}
            check(len(keys) == 3*len(rows) and set(z.files) == keys, "NPZ keys")
            for i, row in rows.items():
                prefix = row["npz_key"] + "__"
                m, pred, t = (z[prefix + k] for k in ("log_rho", "predicted", "trace"))
                if expected is not None:
                    for k, value in (("log_rho", m), ("predicted", pred), ("trace", t)):
                        np.testing.assert_array_equal(value, self.arrays[prefix + k])
                check_trace(t, row["steps"], row["stop_reason"], MAX_STEPS)
                c = fpd.CASES.index(row["constraint"])
                y, metrics = self.replay(m, pred, t, c)
                for key, value in metrics.items():
                    np.testing.assert_allclose(row[key], value, rtol=1.e-13, atol=1.e-14)
                check(row["replay_abs_wrms_error"] < 1.e-12 and row["runtime_s"] > 0, i)
                models[i], responses[i] = m, y
        audits = [audit_row(label, [rows[k + "_" + label] for k in SHORT]) for label in STARTS]
        check(g["per_start_sign_audit"] == audits, "Unpaired starts")
        best = min((r for r in rows.values() if r["constraint"] == "free"),
                   key=lambda r: r["final_j"])
        check(ids == [k + "_" + best["run_id"][5:] for k in SHORT], "Wrong winning triple")
        gap = best["final_j"] - min(rows[i]["final_j"] for i in ids[1:])
        check(gap == g["j_free_minus_min_constrained"] and
              (gap <= J_TOL) == g["j_free_le_min_constrained"], "J closure test")
        check(gap <= J_TOL or g["closure_rounds"] == MAX_ROUNDS, "Premature closure stop")
        gate, fine = self.gates([models[i] for i in ids], [responses[i] for i in ids])
        check(gate == g["gate_metrics"] and fine == g["refined_check"], "Gate replay")
        print("Verified selected fits      steps     J              WRMS          PG       stop")
        for i in ids:
            r = rows[i]
            print(f"{r['constraint']:26s} {r['steps']:4d} {r['final_j']:15.8f} "
                  f"{r['final_wrms']:12.9f} {r['final_pg']:10.6g}  {r['stop_reason']}")
        print(f"{ids[0]} | releases={g['closure_rounds']} | free-minus-min J={gap:+.12g}")
        print(f"Base D-C={gate['delta_wrms']:+.10f} {gate['verdict']} | "
              f"refined D-C={fine['refined_delta_wrms']:+.10f} {fine['refined_verdict']}")
        print(f"{len(rows)} full finite traces; max WRMS replay error "
              f"{max(r['replay_abs_wrms_error'] for r in rows.values()):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Read-only full shard replay")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=3) as pool:
        experiment = Experiment(pool)
        experiment.verify(None if args.verify else experiment.solve())
