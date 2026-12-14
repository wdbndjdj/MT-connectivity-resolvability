"""Read-only Wave 5 audit; run python -B verify_wave5.py [--data-only].

verify_data(data_dir, baseline_dir, tables_dir) also accepts staged, path-like
directories. It verifies the saved prediction replay (not a new inversion),
the objective, gates, finite-strike metrics and generated table inputs without
writing files. The default CLI additionally checks the revised sources.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from scipy.special import ndtr, ndtri, roots_legendre
from scipy.stats import chi2, ncx2


HERE = Path(__file__).resolve().parent
STANDALONE = (HERE.parent / "field_profile_demo.py").is_file()
ROOT = HERE.parent if STANDALONE else (HERE.parent.parent if HERE.name == "shards" else HERE.parent)
PROJECT = HERE.parent if STANDALONE else (ROOT / "MT-connectivity-GJI" if HERE.name == "shards" else HERE)
RELEASE = ROOT / "wave4_baseline_release"
TABLES = HERE / "generated_tables"
DEFAULT_PREVIEW = (HERE / "fig12_preview.png") if STANDALONE else (ROOT / "wave5_work" / "fig12_preview.png")
PDF_HASH = "4597473d63d67fab5d249d9b3a98d02b99e082b6f780c2f109201fd47822b06e"
# SHA256 of the sorted lines "<sha256>  <relative POSIX path>\n" for all
# 133 original CSV/NPZ files, including their case-sensitive filenames.
DATA_HASH = "2d24601a368dc9c26cec4e353c9cfddc6b210ccf80f14894471ea3379250abf0"
# These working-tree inputs are pinned separately. The tipper summary differs
# from the release copy only in provenance; its working hash is in MANIFEST.sha256.
INPUT_HASHES = {
    "umatilla_profile_summary.json": "66395a53daecd3b19a10442bbf7144e45e6c74faae6ad7e229f8e7591ce7b0a8",
    "wave4_3d_summary.json": "39b8b3e8b30c24465e18d89560069f2b8d3821d8a09d170c2eec4ac1f4d7f313",
    "tipper_summary.json": "5f4e0f06343dbe49b06f9a16cc68b1e4217b366eff4525e2f434b2dde6218173",
    "source/edis.zip": "c5d26888a3b19cb6776476807fc3fef92668ac53164c4a06687b7eb2c59f1c0f",
}
CASES = ("free", "connected", "disconnected")
TAGS = ("free", "conn", "disconn")
STARTS = ("halfspace_100", "wave4_free", "wave4_conn_unconstrained",
          "wave4_disconn_unconstrained")
SCENARIOS = {"S1_roof_1ohm": (0, 1), "S2_basal_3ohm": (49, 62),
             "S3_offset_line": (0, 13), "S4_weak_seam_3d": (47, 13)}
CONTROL = "central_M000_M013"
SIG = np.array([.05, 1.5])
TABLE_FILES = ("table4_wave5.tex", "tableS14_wave5.tex",
               "tableS17_multistart.tex", "tableS18_3d_mesh_sensitivity.tex")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def close(x, y, label, tol=1.e-10):
    if isinstance(y, (bool, np.bool_, str)):
        require(str(x).lower() == str(y).lower(), f"{label}: {x!r} != {y!r}")
    else:
        require(abs(float(x) - float(y)) <= tol, f"{label}: {x!r} != {y!r}")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_baseline(baseline_dir=PROJECT / "data", release=RELEASE):
    """Pin the original PDF (when present) and the full 133-file Wave 4 CSV/NPZ inventory."""
    pdf_verified = None
    if release is not None and (release / "MT_connectivity_PEPI_final.pdf").is_file():
        require(sha(release / "MT_connectivity_PEPI_final.pdf") == PDF_HASH,
                "Wave 4 baseline manuscript SHA-256 mismatch")
        pdf_verified = PDF_HASH
        original = release / "github_repo" / "data"
        names = sorted(p.relative_to(original).as_posix() for p in original.rglob("*")
                       if p.is_file() and p.suffix.lower() in (".csv", ".npz"))
        lines = []
        for name in names:
            expected = sha(original / name)
            require(sha(baseline_dir / name) == expected, "Wave 4 changed: " + name)
            lines.append(f"{expected}  {name}\n")
    else:
        names = sorted(p.relative_to(baseline_dir).as_posix() for p in baseline_dir.rglob("*")
                       if p.is_file() and p.suffix.lower() in (".csv", ".npz")
                       and not p.name.startswith("wave5_"))
        lines = [f"{sha(baseline_dir / name)}  {name}\n" for name in names]
    require(len(lines) == 133 and hashlib.sha256("".join(lines).encode()).hexdigest() == DATA_HASH,
            f"Wave 4 inventory or digest changed (count={len(lines)})")
    for name, expected in INPUT_HASHES.items():
        require(sha(baseline_dir / name) == expected, "Wave 4 source changed: " + name)
    return {"pdf_sha256": pdf_verified, "csv_npz_count": len(lines), "inventory_sha256": DATA_HASH}


def finite(value, label):
    if isinstance(value, dict):
        for k, v in value.items():
            finite(v, f"{label}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            finite(v, f"{label}[{i}]")
    elif isinstance(value, (str, float)):
        try:
            f = float(value)
        except ValueError:
            return
        require(math.isfinite(f), f"{label}: non-finite {value!r}")


def read_json(path, wave5=True):
    def unique(items):
        result = dict(items)
        require(len(items) == len(result), f"{path}: repeated JSON key")
        return result
    obj = json.loads(path.read_bytes(), object_pairs_hook=unique)
    require(isinstance(obj, dict) and obj, f"{path}: empty/invalid JSON")
    if wave5:
        finite(obj, str(path))
    return obj


def read_csv(path, wave5=True):
    stream = io.StringIO(path.read_bytes().decode("utf-8-sig"), newline="")
    reader = csv.DictReader(stream, strict=True)
    rows = list(reader)
    require(rows and len(set(reader.fieldnames)) == len(reader.fieldnames)
            and all(None not in r and None not in r.values() for r in rows),
            f"{path}: malformed or empty CSV")
    if wave5:
        finite(rows, str(path))
    return rows


def arrays(path):
    with np.load(io.BytesIO(path.read_bytes()), allow_pickle=False) as z:
        require(z.files and len(z.files) == len(set(z.files)), f"{path}: empty/duplicate NPZ member")
        out = dict(z)
    for k, v in out.items():
        if v.dtype.kind in "biufc":
            require(np.isfinite(v).all(), f"{path}/{k}: non-finite")
        else:
            require(v.dtype.kind in "SU", f"{path}/{k}: invalid dtype")
            finite(v.astype(str).tolist(), f"{path}/{k}")
    return out


def indexed(rows, keys):
    idx = {tuple(row[k] for k in keys): row for row in rows}
    require(len(idx) == len(rows), f"duplicate row key {keys}")
    return idx


def objective(m, chi, z, err, reg):
    """Original weighted first differences plus host boundary, no fitted scale."""
    dx, dz = np.diff(z["x_edges_km"]), np.diff(z["z_edges_km"])
    u = m - np.log(100.)
    hx = np.diff(u, axis=1) * np.sqrt(2*dz[:, None]/(dx[1:]+dx[:-1]))
    hz = np.diff(u, axis=0) * np.sqrt(2*dx/(dz[1:]+dz[:-1])[:, None])
    bot = u[-1] * np.sqrt(2*dx/dz[-1])
    d = np.concatenate([hx.ravel(), hz.ravel(), bot])
    penalty = 2*np.sum(np.hypot(d, .05)-.05) if reg else d @ d
    scale = np.mean((z["floors"][1]/z["sigma"][err][:, z["mask"], :])**2)
    return chi/scale + 4*penalty


def gate(res):
    n = res[0].size
    ss = np.sum(res**2, axis=(1, 2, 3))
    rms = np.sqrt(ss/n)
    q = ncx2.ppf(.999, n, .1**2)
    ok = ss <= q
    distance = np.linalg.norm(res[2]-res[1])
    threshold = max(0., distance*(ndtri(.95)+.1-distance/2))
    diff = ss[2]-ss[1]
    passed = ok[0] and (ok[1] or ok[2])
    if not passed:
        second, verdict = "not_reached", "abstain_absolute_misfit"
    elif ok[1] and ok[2]:
        second, verdict = "mixed", "abstain_both_paths_adequate"
    elif abs(diff)/2 <= threshold:
        second, verdict = "insufficient_contrast", "abstain_weak_contrast"
    else:
        second = "connected_only" if ok[1] else "disconnected_only"
        verdict = "conditional_" + second
    out = dict(n_data=n, chi2_limit=q, wrms_limit=np.sqrt(q/n),
               delta_wrms=rms[2]-rms[1], delta_chi2=diff,
               path_distance_sigma=distance, analytic_lr_threshold=threshold,
               gate1="pass" if passed else "fail", gate2=second, verdict=verdict)
    for i, tag in enumerate(TAGS):
        out["adequate_"+tag] = ok[i]
        out["wrms_"+tag], out["chi2_"+tag] = rms[i], ss[i]
        out["wrms_te_"+tag], out["wrms_tm_"+tag] = np.sqrt(np.mean(res[i]**2, (1, 2)))
        if i:
            out[tag+"_minus_free_wrms"] = rms[i]-rms[0]
            out[tag+"_minus_free_chi2"] = ss[i]-ss[0]
    return out


def check_trace(t, n, status, label):
    require(0 <= n <= 240 and t.shape == (241, 9), f"{label}: length/capacity")
    require(np.array_equal(t[:n+1, 0], np.arange(n+1)) and not t[n+1:].any(),
            f"{label}: trace gap, truncation or invalid padding")
    active = t[:n+1]
    require(np.all(active[:, 1:3] > 0) and np.all(active[:, 3] >= 0)
            and np.all(np.diff(active[:, 2]) < 0), f"{label}: invalid descent history")
    tiny = ((-np.diff(active[:, 2])/active[:-1, 2] < 1.e-5)
            & (abs(active[1:, 1]/active[:-1, 1]-1.) < 1.e-5))
    stable = np.r_[False, False, tiny[:-1] & tiny[1:]][:n+1]
    require(not stable[:-1].any() and not np.any(active[:-1, 3] < 1.e-5),
            f"{label}: step after stopping criterion")
    expected = ("stationary" if active[-1, 3] < 1.e-5 else
                "stable_objective_and_wrms" if stable[-1] else
                "iteration_limit" if n == 240 else None)
    require(status == expected, f"{label}: stop {status!r} not supported by trace")


def check_field(data, baseline):
    old = arrays(baseline / "umatilla_profile_models.npz")
    z = arrays(data / "wave5_umatilla_profile_models.npz")
    info = read_json(data / "wave5_umatilla_summary.json")
    runs = read_csv(data / "wave5_umatilla_multistart.csv")
    group_keys = ("error_model", "regularizer")
    demo_rows = read_csv(data / "wave5_umatilla_profile_demo.csv")
    demo = indexed(demo_rows, group_keys)
    require(list(runs[0]) == ("error_model regularizer init_label constraint phase steps "
            "stop_reason final_pg final_j final_wrms delta_wrms verdict").split(), "multistart header")
    previous = list(read_csv(baseline / "umatilla_profile_demo.csv", False)[0])
    require(list(demo_rows[0]) == previous + ("j_free j_conn j_disconn pg_free pg_conn pg_disconn "
            "best_free_init closure_rounds j_free_le_min_constrained sign_stable_across_starts").split(),
            "selected-fit header does not extend the Wave 4 columns")
    groups = indexed(info["groups"], group_keys)
    for key, val in (("max_steps", 240), ("j_consistency_tol", 1.e-6), ("step_tol", 1.e-5),
                     ("pg_tol", 1.e-5), ("lambda", 4.), ("tv_eps", .05)):
        close(info["config"][key], val, "configuration: "+key, 0)
    mutable = {"log_rho", "rho_ohm_m", "predicted", "trace", "steps", "stop_reason"}
    for key in old.keys()-mutable:
        require(np.array_equal(z[key], old[key]), "changed Wave 4 input: "+key)
    require(z["mask"].sum() == 150 and np.array_equal(z["hypotheses"], CASES),
            "expected 600 paired scalars and three ordered hypotheses")
    require(z["refined_predicted"].shape == (3, 2, 3, 2, 20, 8, 2), "refined forward array shape")
    require(len(groups) == len(demo) == 6 and groups.keys() == demo.keys(), "expected six groups")
    a = {k.removeprefix("multistart_"): v for k, v in z.items() if k.startswith("multistart_")}
    count = len(runs)
    shapes = {"trace": (241, 9), "log_rho": (15, 26), "predicted": (2, 20, 8, 2),
              "steps": (), "group": (2,), "run_id": (), "constraint": (), "status": (),
              "final_j": (), "final_pg": (), "final_wrms": (), "phase": (),
              "init_label": (), "replay_abs_wrms_error": (), "comparison_index": (3,),
              "comparison_scope": (), "delta_wrms": (), "verdict": ()}
    for k, shape in shapes.items():
        require(a[k].shape == (count,)+shape, "wrong multistart shape: "+k)
    for k in ("group", "steps", "comparison_index"):
        require(a[k].dtype.kind in "iu", "non-integer "+k)
    sel = z["selected_run_index"]
    require(sel.shape == (3, 2, 3) and sel.dtype.kind in "iu" and np.all((0 <= sel) & (sel < count)),
            "invalid indices of selected runs")
    for dst, src in (("log_rho", "log_rho"), ("predicted", "predicted"), ("trace", "trace"),
                     ("steps", "steps"), ("stop_reason", "status")):
        require(np.array_equal(z[dst], a[src][sel]), f"selected {dst} differs from trajectory")
    require(np.allclose(np.exp(z["log_rho"]), z["rho_ohm_m"], atol=1.e-11, rtol=1.e-13),
            "saved resistivity mismatch")
    by_run = {(int(i), int(j), str(a["run_id"][k])): k for k, (i, j) in enumerate(a["group"])}
    require(len(by_run) == count == sum(len(g["runs"]) for g in groups.values()),
            "duplicate or missing trajectories")
    csv_runs = defaultdict(list)
    for row in runs:
        csv_runs[tuple(row[k] for k in (*group_keys, "init_label", "constraint", "phase"))].append(row)
    largest = 0.
    signs, consistent, abstain = {}, [], []
    for (err, reg), group in groups.items():
        i, j = group["error_idx"], group["reg_idx"]
        require((err, reg) == (old["error_models"][i], old["regularizers"][j]), "group indexing")
        record = demo[err, reg]
        label = f"{err}/{reg}"
        def residual(y):
            return ((y-old["observation"])/old["sigma"][i])[:, old["mask"], :]
        metrics = gate(np.stack([residual(y) for y in z["predicted"][i, j]]))
        doubled = gate(np.stack([residual(y) for y in z["refined_predicted"][i, j]]))
        for key in ("wrms_free", "wrms_conn", "wrms_disconn", "delta_wrms", "delta_chi2", "verdict"):
            for row in (group["refined_check"], record):
                close(row["refined_"+key], doubled[key], f"{label}: refined {key}",
                      5.e-8 if "chi2" in key else 1.e-12)
        for key, value in metrics.items():
            tol = 5.e-8 if "chi2" in key else 1.e-12
            for row in (group["gate_metrics"], record):
                close(row[key], value, f"{label}: {key}", tol)
        abstain.append(metrics["verdict"].startswith("abstain_"))
        starts, comparisons = set(), {}
        free_j = []
        ids = indexed(group["runs"], ("run_id",))
        for (rid,), run in ids.items():
            k = by_run[i, j, rid]
            lab = f"{label}/{rid}"
            case, start = run["constraint"], run["init_label"]
            require(case in CASES and case == a["constraint"][k], f"{lab}: wrong constraint")
            require(a["phase"][k] == run["phase"] and a["init_label"][k] == start,
                    f"{lab}: phase/start mismatch")
            n, status = int(a["steps"][k]), a["status"][k]
            trace = a["trace"][k]
            check_trace(trace, n, status, lab)
            if run["phase"] == "multistart_free":
                require(case == "free", f"{lab}: unreleased start")
                starts.add(start)
                if start in STARTS:
                    idx = STARTS.index(start)-1
                    y0 = old["initial_predicted"] if idx < 0 else old["predicted"][i, j, idx]
                    close(trace[0, 1], np.sqrt(np.mean(residual(y0)**2)), lab+": start WRMS", 1.e-10)
            if case == "free":
                free_j.append(float(run["final_j"]))
            m = a["log_rho"][k]
            require(m.min() >= np.log(.05)-1.e-11 and m.max() <= np.log(5000.)+1.e-11,
                    f"{lab}: unphysical resistivity")
            if case == "connected":
                require(m[old["link"]].max() <= np.log(10.)+1.e-11, f"{lab}: broken link")
            elif case == "disconnected":
                require(m[old["anchors"]].max() <= np.log(10.)+1.e-11
                        and m[old["barrier"]].min() >= np.log(100.)-1.e-11, f"{lab}: broken barrier")
            res = residual(a["predicted"][k])
            ss = np.sum(res**2)
            wrms = np.sqrt(ss/600)
            obj = objective(m, ss, old, i, j)
            close(obj, trace[n, 2], lab+": J replay", 2.e-8)
            close(run["final_chi2"], ss, lab+": chi-square", 5.e-8)
            replay = float(run["replay_abs_wrms_error"])
            require(0 <= replay < 1.e-12, lab+": reported replay")
            close(a["replay_abs_wrms_error"][k], replay, lab+": NPZ replay", 0.)
            largest = max(largest, replay, abs(wrms-trace[n, 1]), abs(wrms-run["final_wrms"]),
                          abs(wrms-a["final_wrms"][k]))
            candidates = csv_runs[err, reg, start, case, run["phase"]]
            row = next((r for r in candidates if abs(float(r["final_j"])-trace[n, 2]) < 1.e-9), None)
            require(row is not None, f"{lab}: missing multistart CSV entry")
            candidates.remove(row)
            for key, val in (("steps", n), ("stop_reason", status), ("final_pg", trace[n, 3]),
                             ("final_j", trace[n, 2]), ("final_wrms", trace[n, 1])):
                close(row[key], val, f"{lab}: CSV {key}", 1.e-12)
                close(run[key], val, f"{lab}: JSON {key}", 1.e-12)
                if key.startswith("final_"):
                    close(a[key][k], val, f"{lab}: NPZ {key}", 1.e-12)
            triple = [by_run[i, j, token] for token in run["comparison_run_ids"]]
            scope = run["comparison_scope"]
            require(scope in {"selected", "paired_start", "closure_refit", "selected_group_only"}
                    and a["comparison_scope"][k] == scope
                    and np.array_equal(triple, a["comparison_index"][k])
                    and tuple(a["constraint"][triple]) == CASES, lab+": invalid comparison")
            if scope in {"selected", "selected_group_only"}:
                require(np.array_equal(triple, sel[i, j]), lab+": selected comparison")
            require((k in triple) == (scope != "selected_group_only"), lab+": unmatched endpoint")
            if tuple(triple) not in comparisons:
                comparisons[tuple(triple)] = gate(np.stack([residual(y) for y in a["predicted"][triple]]))
            paired = comparisons[tuple(triple)]
            for key in ("delta_wrms", "verdict"):
                for value in (row[key], run[key], a[key][k]):
                    close(value, paired[key], f"{lab}: paired {key}", 1.e-12)
        require(set(STARTS) <= starts, label+": missing free starts")
        for h, (case, tag) in enumerate(zip(CASES, TAGS)):
            rid = group["selected_"+("best_free" if h == 0 else tag)+"_run_id"]
            k = sel[i, j, h]
            require(k == by_run[i, j, rid] and a["constraint"][k] == case,
                    label+": wrong selected "+case)
            for field, key in (("j", "final_j"), ("pg", "final_pg"), ("steps", "steps"), ("stop", "status")):
                close(record[field+"_"+tag], a[key][k], label+": "+field+"_"+tag, 1.e-12)
        jf, jc, jd = a["final_j"][sel[i, j]]
        require(jf <= min(free_j)+1.e-6, label+": not the minimum-J free candidate")
        gap = jf-min(jc, jd)
        ok = bool(gap <= 1.e-6)
        close(group["j_free_minus_min_constrained"], gap, label+": J difference")
        close(group["j_free_le_min_constrained"], ok, label+": JSON J flag")
        close(record["j_free_le_min_constrained"], ok, label+": CSV J flag")
        close(record["free_objective_above_constrained"], gap > 1.e-7, label+": legacy J flag")
        close(record["best_free_init"], a["init_label"][sel[i, j, 0]], label+": best free start")
        tails = [a["trace"][k, max(0, a["steps"][k]-4):a["steps"][k]+1, 1] for k in sel[i, j, 1:]]
        close(record["delta_tail_min"], tails[1].min()-tails[0].max(), label+": last-five minimum")
        close(record["delta_tail_max"], tails[1].max()-tails[0].min(), label+": last-five maximum")
        consistent.append(ok)
        close(record["closure_rounds"], group["closure_rounds"], label+": closure rounds")
        require(group["closure_rounds"] == sum(r["phase"] == "closure_free" for r in group["runs"]),
                label+": closure trajectory count")
        sign = int(np.sign(metrics["delta_wrms"]))
        start_signs = group["start_signs"]
        require(set(STARTS) <= start_signs.keys() and all(s in (-1, 0, 1, None)
                for s in start_signs.values()), label+": invalid start-sign audit")
        for pair in group["per_start_sign_audit"]:
            delta = pair["disconn_wrms"]-pair["conn_wrms"]
            close(pair["delta_wrms"], delta, label+": paired delta", 1.e-12)
            ix = [by_run[i, j, token] for token in pair["paired_run_ids"]]
            require(tuple(a["constraint"][ix]) == CASES and a["init_label"][ix[0]] == pair["init_label"]
                    and np.array_equal(a["comparison_index"][ix[0]], ix), label+": start pairing")
            for tag, index in zip(TAGS, ix):
                close(pair[tag+"_wrms"], a["final_wrms"][index], label+": audit WRMS", 1.e-10)
                close(pair[tag+"_j"], a["final_j"][index], label+": audit J", 1.e-8)
            close(pair["verdict"], a["verdict"][ix[0]], label+": audit verdict")
            if pair["init_label"] in STARTS:
                close(start_signs[pair["init_label"]], np.sign(delta), label+": paired sign")
        complete = all(s is not None for s in start_signs.values())
        close(group["sign_audit_complete"], complete, label+": sign audit coverage")
        stable = bool(sign and all(s == sign for s in start_signs.values()))
        close(group["sign_stable_across_starts"], stable, label+": JSON stability")
        close(record["sign_stable_across_starts"], stable, label+": CSV stability")
        signs[i, j] = sign if stable else 0
    require(largest < 1.e-12, f"max WRMS replay error {largest:g} is not <1e-12")
    flags = dict(all_j_consistent=all(consistent), all_abstain=all(abstain),
                 any_iteration_limit_remaining=bool(np.any(z["stop_reason"] == "iteration_limit")),
                 any_run_iteration_limit=bool(np.any(a["status"] == "iteration_limit")),
                 l2_irls_sign_reversal_stable=signs[2, 0]*signs[2, 1] == -1)
    return flags, dict(trajectories=count, max_wrms_replay_error=float(largest),
                       longest_trace=int(a["steps"].max())+1)


def archive_difference(z, baseline, periods, stations):
    """Apply the archived primary correction anew to the 480 central scalars."""
    def rows(table):
        return [r for r in read_csv(baseline / f"strike_fine_{table}.csv", False)
                if float(r["strike_km"]) == 20.]
    bias = {(r["mode"], float(r["period_s"])): np.array(
            [float(r[k+"_primary"])-float(r[k+"_exact"]) for k in ("lnrho", "phase")])
            for r in rows("primary")}
    sites = {(r["mode"], float(r["period_s"]), float(r["x_km"])): r for r in rows("stations")}
    require(len(bias) == 10 and len(sites) == 120, "fine-grid control incomplete")
    errors = []
    for (mode, t, x), r in sites.items():
        for model, state in ((0, "open"), (13, "floor")):
            archived = np.array([float(r["lnrho_"+state]), float(r["phase_"+state+"_deg"])])
            actual = z["centre_"+mode][periods.index(t), list(z["model_ids"]).index(model),
                                      stations.index(x)]
            errors.extend(abs((actual-(archived-bias[mode, t]))/SIG))
    require(len(errors) == 480 and max(errors) < 1.e-7, "480-scalar control mismatch")
    return float(max(errors))


def check_risk(row, z, nodes, weights):
    """Reproject the fine-grid data and independently integrate both acceptance regions."""
    scenario, mode = row["scenario"], row["mode"]
    ids = (0, 13) if scenario == CONTROL else SCENARIOS[scenario]
    modes = ("TE", "TM") if mode == "Joint" else (mode,)
    offset = scenario == "S3_offset_line"
    label = f"{scenario}/{mode}"

    def vector(name):
        models = list(z["offset_model_ids" if name == "offset" else "model_ids"])
        return np.stack([np.concatenate([(z[name+"_"+m][:, models.index(i)]/SIG).ravel()
                                         for m in modes]) for i in ids])
    actual, pair = vector("offset" if offset else "centre"), vector("template")
    n = pair.shape[1]
    d = np.linalg.norm(pair[1]-pair[0])
    axis = (pair[1]-pair[0])/d
    matched = np.linalg.norm(actual[1]-actual[0])
    for key, expected in dict(grid="fine", truth_source="3D", templates="2D", aspect=1.,
                              half_km=10., full_km=20., y_km=5. if offset else 0.,
                              y_over_H=.5 if offset else 0., open_id=f"M{ids[0]:03d}",
                              bridge_id=f"M{ids[1]:03d}", n=n, template_d=d, matched_d=matched,
                              matched_error=ndtr(-matched/2)).items():
        close(row[key], expected, label+": "+key)
    q = chi2.ppf(.95, n)
    lo, hi = max(0., d/2-np.sqrt(q)), d/2+np.sqrt(q)
    x = lo+(hi-lo)*(nodes+1)/2
    errors, passes, wrong = [], [], []
    for h, side in enumerate(("open", "bridge")):
        v = actual[h]-pair.mean(axis=0)
        mean = v @ axis
        nc = np.linalg.norm(v-mean*axis)**2
        close(row[side+"_projected_mean"], mean, label+": projection")
        close(row[side+"_orthogonal_nc"], nc, label+": orthogonal nc", 1.e-8)
        errors.append(ndtr((1-2*h)*mean))
        close(row["miss" if h else "false_bridge"], errors[-1], label+": forced class error")
        cdf = ncx2.cdf(q-(x-d/2)**2, n-1, nc)
        mass = [np.dot(weights*cdf, np.exp(-.5*(x-s*mean)**2))*(hi-lo)/(2*np.sqrt(2*np.pi))
                for s in (-1, 1)]
        passes.append(sum(mass))
        wrong.append(mass[1-h])
        close(row[side+"_abstain95"], 1-passes[-1], label+": rejection", 3.e-8)
        close(row[side+"_wrong_and_issued"], wrong[-1], label+": issued error", 3.e-8)
    for key, value in dict(issued=np.mean(passes), abstain95=1-np.mean(passes),
                           wrong_and_issued=np.mean(wrong), forced_error=np.mean(errors),
                           passes_both=int(max(errors) <= .05 and min(passes) >= .90)).items():
        close(row[key], value, label+": "+key, 3.e-8)
    # At H/zt=1 both acceptance probabilities can underflow. Check ratios
    # from log probabilities, never by dividing rounded probabilities.
    for prefix in ("", "open_", "bridge_"):
        logp = float(row[prefix+"log10_issued"])
        logw = float(row[prefix+"log10_wrong_and_issued"])
        require(logw <= logp+1.e-10 and logp <= 1.e-10, label+": invalid log probabilities")
        close(row[prefix+"error_if_issued"], 10**(logw-logp), label+": conditional error", 1.e-9)


def check_mesh(data, baseline):
    stem = "wave5_3d_fine_h1"
    info, z = read_json(data / (stem+".json")), arrays(data / (stem+".npz"))
    keys = ("scenario", "mode")
    rows = indexed(read_csv(data / (stem+".csv")), keys)
    summary_rows = indexed(info["rows"], keys)
    original = read_json(baseline / "wave4_3d_summary.json", False)["finite_strike"]
    periods, stations = original["periods_s"], original["stations_km"]
    require(info["grid"] == dict(name="fine", m=4, extent_km=120., air_Sm=1.e-8)
            and info["aspect"] == 1. and info["length_km"] == 20.
            and info["periods_s"] == periods and info["stations_km"] == stations
            and info["sigma"] == SIG.tolist(), "fine-grid design changed")
    base = indexed([r for r in read_csv(baseline / "wave4_3d_blind.csv", False)
                    + original["central_pair_joint_control"] if float(r["aspect"]) == 1.], keys)
    require(rows.keys() == summary_rows.keys() == base.keys() and len(rows) == 13,
            "expected 4 scenarios x 3 channels + central control")
    models = [0, 1, 13, 47, 49, 62]
    for k, vals in dict(model_ids=models, period_indices=list(range(12, 17)),
                        offset_model_ids=[0, 13]).items():
        require(np.array_equal(z[k], vals), "wrong 3-D axis: "+k)
    for mode in ("TE", "TM"):
        for block, m in (("centre", 6), ("offset", 2), ("template", 6)):
            arr = z[block+"_"+mode]
            require(arr.shape == (5, m, 12, 2) and np.max(abs(arr[..., 1])) < 90,
                    f"invalid {block} {mode} channels")
            if block != "template":
                require(np.array_equal(arr, arr[:, :, ::-1]), f"lost {block} {mode} symmetry")
    delta = archive_difference(z, baseline, periods, stations)
    archive = info["archive_checks"]
    require(archive["compared_scalars"] == 480 and 0 <= archive["max_abs_diff_sigma"] < 1.e-7,
            "incorrect fine-grid archive count/error")
    close(archive["max_abs_diff_sigma"], delta, "archive mismatch", 1.e-12)
    solves = indexed(info["solves"], ("period_idx", "model_idx", "mode"))
    ports = indexed(info["offset_checks"], ("period_idx", "model_idx"))
    require(len(solves) == 60 and len(ports) == 10, "3-D solves/offset checks missing")
    # The fine control fixes both the geometry and the mode-specific edge count.
    grid_fields = ("nx", "ny", "nz", "unknowns")
    reference = {(r["mode"], float(r["period_s"])): tuple(int(r[k]) for k in grid_fields)
                 for r in read_csv(baseline / "strike_fine_solves.csv", False)
                 if float(r["strike_km"]) == 20. and r["model"] == "M000"}
    require(len(reference) == 10, "fine geometry control incomplete")
    for p, t in enumerate(periods, 12):
        for model in models:
            for mode in ("TE", "TM"):
                r = solves[p, model, mode]
                close(r["period_s"], t, "3-D period")
                require(tuple(r[k] for k in grid_fields) == reference[mode, t],
                        f"changed fine mesh at period {p}, {mode}, M{model:03d}")
                require(r["model_id"] == f"M{model:03d}" and 0 <= r["residual"] < 1.e-6
                        and 0 <= r["centre_check_rel_err"] < 1.e-10, "invalid fine solve")
            if model in (0, 13):
                port = ports[p, model]
                close(port["period_s"], t, "offset period")
                require(port["model_id"] == f"M{model:03d}" and 1 <= port["tensor_cond"] < 1.e3,
                        "wrong model or ill-conditioned offset tensor")
    maximum = max(r["residual"] for r in solves.values())
    require(0 <= info["max_residual"] < 1.e-6, "3-D max residual")
    close(info["max_residual"], maximum, "3-D residual maximum", 1.e-15)
    nodes, weights = roots_legendre(144)
    for key, row in rows.items():
        check_risk(row, z, nodes, weights)
        for name, expected in summary_rows[key].items():
            close(row[name], expected, f"{key}: JSON vs CSV {name}", 1.e-12)
        for name, short in (("miss", "miss"), ("false_bridge", "false"),
                            ("forced_error", "forced"), ("abstain95", "abstain"),
                            ("error_if_issued", "error_if_issued"),
                            ("wrong_and_issued", "wrong_and_issued"), ("issued", "issued")):
            a, b = float(base[key][name]), float(row[name])
            close(row["base_"+name], a, f"{key}: base {name}")
            close(row["fine_"+name], b, f"{key}: fine {name}")
            close(row["diff_"+short+"_pp"], (b-a)*100, f"{key}: pp {name}")
    def rank(table, mode):
        return sorted(SCENARIOS, key=lambda s: float(table[s, mode]["miss"]))
    ordering = rank(base, "Joint") == rank(rows, "Joint")
    close(info["h1_scenario_order_unchanged"], ordering, "Joint scenario order")
    for key, row in rows.items():
        scenario, mode = key
        old_order, new_order = rank(base, mode), rank(rows, mode)
        old_rank, new_rank = ((0, 0) if scenario == CONTROL else
                              (old_order.index(scenario)+1, new_order.index(scenario)+1))
        old_pass, new_pass = int(base[key]["passes_both"]), int(row["passes_both"])
        for field, val in dict(base_rank=old_rank, fine_rank=new_rank,
                               rank_unchanged=old_rank == new_rank,
                               order_unchanged=old_order == new_order,
                               base_passes_both=old_pass, fine_passes_both=new_pass,
                               conclusion_unchanged=old_pass == new_pass).items():
            close(row[field], val, f"{key}: {field}")
    return ordering, dict(solves=len(solves), max_residual=maximum,
                          archive_max_abs_diff_sigma=delta, compared_scalars=480)


def verify_data(data_dir, baseline_dir, tables_dir):
    """Fail closed on malformed staged output; no printing or filesystem writes."""
    flags, field = check_field(data_dir, baseline_dir)
    ordering, mesh = check_mesh(data_dir, baseline_dir)
    flags["h1_scenario_order_unchanged"] = ordering
    key_numbers = read_json(tables_dir / "wave5_key_numbers.json")
    for key, value in flags.items():
        require(key_numbers[key] is value, "inconsistent headline flag: "+key)
    for meta, expected in (("wave5_umatilla_summary.json", {"wave5_umatilla_multistart.csv",
                             "wave5_umatilla_profile_demo.csv", "wave5_umatilla_profile_models.npz"}),
                           ("wave5_3d_fine_h1.json", {"wave5_3d_fine_h1.npz", "wave5_3d_fine_h1.csv"})):
        doc = read_json(data_dir / meta)
        hashes = doc["provenance"]["output_sha256"]
        require(set(hashes) == expected, f"{meta}: incomplete output hashes")
        for name in expected:
            require(sha(data_dir / name) == hashes[name], f"{name}: SHA-256 mismatch")
        if "umatilla" in meta:
            c = doc["checks"]
            require(c["n_complete_traces"] == field["trajectories"] and c["trace_capacity"] == 241
                    and c["n_replayed"] == 18 and c["longest_trace"] == field["longest_trace"]
                    and 0 <= c["max_abs_wrms_error"] < 1.e-12
                    and 0 <= c["max_selected_replay_error"] < 1.e-12, "invalid replay/trace summary")
            fresh = indexed(doc["selected_forward_replays"], ("error_model", "regularizer", "constraint"))
            require(len(fresh) == 18 and all(0 <= r["abs_wrms_replay_error"] < 1.e-12
                                           for r in fresh.values()), "selected model replay incomplete")
    check_publication_numbers(key_numbers, field, mesh, data_dir, tables_dir)
    return dict(field=field, mesh=mesh, flags=flags)


def check_publication_numbers(key, field, mesh, data, tables):
    """Reconcile displayed rates with machine-readable, pre-rounding results."""
    demo = read_csv(data / "wave5_umatilla_profile_demo.csv")
    multi = read_csv(data / "wave5_umatilla_multistart.csv")
    fine = read_csv(data / "wave5_3d_fine_h1.csv")
    wrms = [float(r["wrms_"+s]) for r in demo for s in TAGS]
    for k, expected in dict(selected_fits=18, n_data=600, min_wrms=min(wrms), max_wrms=max(wrms),
                            trajectory_count=field["trajectories"], longest_trace=field["longest_trace"],
                            n_adequate=sum(x <= 1.089941162316008 for x in wrms),
                            wrms_limit=1.089941162316008, h1_max_residual=mesh["max_residual"],
                            h1_archive_max_abs_diff_sigma=mesh["archive_max_abs_diff_sigma"]).items():
        close(key[k], expected, "headline "+k, 1.e-12)
    context = key["wave4_context"]
    for name, expected in (("core48_tm_pair_lower", "28.31"), ("core48_joint_minimax", "4.57"),
                           ("catalogue147_joint_lower", "47.39"), ("M143_M111_joint_error", "46.90"),
                           ("M143_M111_joint_tipper_error", "46.88")):
        require(f"{100*context[name]:.2f}" == expected, name+": incorrect numerical scope")
    offgrid = context["offgrid_reference_weak_seam"]
    for name, expected in dict(total=65536, issued=14691, wrong_and_issued=5185,
                               wrong_over_all=5185/65536, withheld_over_all=50845/65536,
                               wrong_over_issued=5185/14691).items():
        close(offgrid[name], expected, "off-grid "+name, 1.e-12)
    for name, value in (("full", 211/400), ("cross_seed", 192/380)):
        close(context["forced_gap_delta_wrms_auc"][name], value, "gap AUC "+name, 1.e-12)
    require(context["synthetic_depth_km"] == [10, 15] and context["field_anchor_depth_km"] == [3.4, 4.5],
            "synthetic / observed depths")

    def rows(name, label, prefix, count):
        text = tex_source(tables / name)
        require(text.count(r"\caption{") == text.count(r"\label{tab:"+label+"}") == 1 and
                not re.search(r"(?i)(?<![a-z])(?:nan|[+-]?inf(?:inity)?)(?![a-z])", text),
                "missing caption/label or non-finite table: "+name)
        result = [[v.strip() for v in line.strip().removesuffix(r"\\").split("&")]
                  for line in text.splitlines() if re.match(prefix, line.strip()) and "&" in line]
        require(len(result) == count, f"{name}: expected {count} body rows, found {len(result)}")
        return result

    def displayed(cell, value, digits):
        token = re.sub(r"\\times10\^\{(-?\d+)\}", r"e\1", cell.strip("$"))
        raw = float(value)
        goal = float(f"{raw:.2e}" if "e" in token else f"{raw:.{digits}f}")
        close(token, goal, f"table value {cell} for {raw}", 0.)

    prefix = r"^(?:Reported|5\\%|10\\%)"
    t4 = rows(TABLE_FILES[0], "umatilla", prefix, 6)
    s14 = rows(TABLE_FILES[1], "meshfield", prefix, 6)
    s17 = rows(TABLE_FILES[2], "multistart", prefix, len(multi))
    s18 = rows(TABLE_FILES[3], "mesh3d", r"^(?:S[1-4]|Centre)\s*&", 23)
    for a, b, r in zip(t4, s14, demo):
        for i, short in enumerate(TAGS):
            displayed(a[2+i], r["wrms_"+short], 4)
            displayed(b[4+i], r["refined_wrms_"+short], 4)
        displayed(a[5], r["delta_wrms"], 6)
        displayed(b[2], r["delta_wrms"], 6)
        displayed(b[3], r["refined_delta_wrms"], 6)
        require((a[6] == "ABSTAIN") == r["verdict"].startswith("abstain_"), "Table 4 verdict")
    stops = {"stationary": "P", "stable_objective_and_wrms": "S", "iteration_limit": "L"}
    require(sum("*" in a[3] for a in s17) == 18 and
            sum("*" in a[3] and a[9] != "--" for a in s17) == 6, "S17: incomplete selected triples")
    for a, r in zip(s17, multi):
        require(len(a) == 11 and a[4] == r["steps"] and a[5] == stops[r["stop_reason"]],
                "S17: missing column or inconsistent stopping diagnostic")
        for i, name, digits in ((6, "final_pg", 3), (7, "final_j", 5), (8, "final_wrms", 5)):
            displayed(a[i], r[name], digits)
        if a[9] != "--":
            require(r["constraint"] == "disconnected", "S17: expected comparison on D row")
            displayed(a[9], r["delta_wrms"], 6)
            require((a[10] == "ABSTAIN") == r["verdict"].startswith("abstain_"), "S17 verdict")
    by_name = {("Centre" if r["scenario"] == CONTROL else r["scenario"][:2], r["mode"]): r for r in fine}
    seen = set()
    for a in s18[:13]:
        require(len(a) == 8, "S18: primary columns")
        r = by_name[a[0], a[1]]
        seen.add((a[0], a[1]))
        displayed(a[2], 100*float(r["base_miss"]), 2)
        displayed(a[3], 100*float(r["fine_miss"]), 2)
        displayed(a[4], r["diff_miss_pp"], 2)
        rank = "--" if a[0] == "Centre" else r["base_rank"]+"/"+r["fine_rank"]
        test = "/".join("P" if int(r[k+"_passes_both"]) else "F" for k in ("base", "fine"))
        require(a[5:] == [rank, test, "No" if r["conclusion_unchanged"] == "True" else "Yes"],
                "S18: rank or conclusion mismatch")
    require(seen == by_name.keys(), "S18: missing primary comparison")
    for block, metrics in ((s18[13:18], (("false_bridge", "false"), ("forced_error", "forced"))),
                           (s18[18:], (("abstain95", "abstain"), ("error_if_issued", "error_if_issued")))):
        require({a[0] for a in block} == {k[0] for k in seen}, "S18: incomplete joint rates")
        for a in block:
            require(len(a) == 7, "S18: complementary columns")
            r = by_name[a[0], "Joint"]
            for col, (metric, short) in zip((1, 4), metrics):
                displayed(a[col], 100*float(r["base_"+metric]), 2)
                displayed(a[col+1], 100*float(r["fine_"+metric]), 2)
                displayed(a[col+2], r["diff_"+short+"_pp"], 2)


def check_figure(tables, pdf, preview):
    """Check both published streams against the rendering linked to these exact inputs."""
    key = read_json(tables / "wave5_key_numbers.json")
    figure = key["figure12"]
    require(figure["fine_points"] == 12 and figure["screened_counts"] == [65536, 14691, 5185],
            "Figure 12: wrong marker count or screening denominators")
    field, = [r for r in key["selected"] if (r["error_model"], r["regularizer"]) == ("5pct", "L2")]
    for name in ("wrms_conn", "wrms_disconn"):
        close(figure[name], float(field[name]), "Figure 12: "+name, 1.e-12)
    close(figure["verdict"], field["verdict"], "Figure 12: verdict")
    for name, value in key["wave4_context"]["forced_gap_delta_wrms_auc"].items():
        close(figure["forced_gap_auc"][name], value, "Figure 12: forced-gap "+name, 1.e-12)
    require(pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
            and b"/Subtype /Image" not in pdf and b"/Subtype /Type3" not in pdf,
            "Figure 12: incomplete or non-vector PDF")
    require(preview.startswith(b"\x89PNG\r\n\x1a\n") and preview[-8:-4] == b"IEND",
            "Figure 12: incomplete preview")
    for k, raw in (("pdf_sha256", pdf), ("preview_sha256", preview)):
        require(hashlib.sha256(raw).hexdigest() == figure[k], "Figure 12 mismatch: "+k)
    return {k: figure[k] for k in ("pdf_sha256", "preview_sha256", "fine_points")}


def verify_forward(data_dir, baseline_dir, workers=4):
    """Re-solve both field equations from each saved model, with no refits."""
    sys.path.insert(0, str(baseline_dir.parent))
    try:
        import field_profile_demo as fpd
    finally:
        sys.path.pop(0)
    old = arrays(baseline_dir / "umatilla_profile_models.npz")
    z = arrays(data_dir / "wave5_umatilla_profile_models.npz")
    engine = fpd.ProfileEngine(old["stations_km"], old["periods_s"])
    for name, grid in (("x_edges_km", engine.X), ("z_edges_km", engine.Z),
                       ("tm_x_edges_km", engine.x), ("tm_z_edges_km", engine.z)):
        require(np.array_equal(old[name], grid), "forward grid mismatch: "+name)
    largest, channels = 0., 0.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, (err, _) in enumerate(z["multistart_group"]):
            y = engine.forward(z["multistart_log_rho"][k], pool=pool)[0]
            r = ((y-old["observation"])/old["sigma"][err])[:, old["mask"], :]
            dy = np.max(abs(y-z["multistart_predicted"][k]))
            dr = abs(np.sqrt(np.mean(r*r))-z["multistart_final_wrms"][k])
            require(dy < 1.e-8 and dr < 1.e-12, f"fresh replay {k}: WRMS {dr:g}, channels {dy:g}")
            largest, channels = max(largest, dr), max(channels, dy)
    return dict(fresh_forward_count=len(z["multistart_group"]), max_abs_wrms_error=float(largest),
                max_abs_channel_error=float(channels))


def tex_source(path):
    raw = path.read_bytes().decode("utf-8-sig")
    # TeX comments must not supply evidence for a published numerical claim.
    return re.sub(r"(?<!\\)%[^\n]*", "", raw)


def plain(tex):
    text = tex.replace(r"\,", "").replace(r"\%", "%").replace("~", " ")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"\\[a-zA-Z]+\*?", " ", text)
    text = re.sub(r"[{}$\\]", " ", text)
    text = re.sub(r"(?:--|[–−—])", "-", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def check_highlights(path):
    lines = [s.rstrip() for s in path.read_bytes().decode("utf-8-sig").splitlines() if s.strip()]
    require(len(lines) == 5 and all(re.match(r"^\s*[-*•]\s+\S", s) and len(s) <= 85 for s in lines),
            f"{path}: expected 5 bullet lines, each <=85 characters including prefix")
    return [len(s) for s in lines]


def check_denominators(text, name):
    n, issued, wrong = 65536, 14691, 5185
    require(all(re.search(rf"\b{v}\b", text) for v in (n, issued, wrong)),
            f"{name}: expected counts N=65,536, I=14,691 and W=5,185")
    rules = ((wrong/n, r"\ball\b|\bdraws?\b|65536|\bw\s+n\b", "per observation"),
             ((n-issued)/n, r"withh|withd|abstain|abstenti|held|50845|\bn-i\s+n\b", "withheld"),
             (wrong/issued, r"issued|among (?:the )?(?:labels|decisions)|14691|\bw\s+i\b", "per label"))
    for rate, context, label in rules:
        token = f"{100*rate:.2f}"
        hits = list(re.finditer(r"\b"+re.escape(token)+r"\b", text))
        require(any(re.search(context, text[max(0, m.start()-85):m.end()+85]) for m in hits),
                f"{name}: missing {token}% {label} with its denominator")
    for pat in (r"7\.91.{0,22}\b(?:of|among)\s+(?:the\s+)?(?:14691\s+)?issued",
                r"35\.29.{0,22}\bof\s+all\s+(?:65536\s+)?(?:draws|observations|trials)",
                r"77\.58.{0,18}\b(?:were\s+)?issued\b"):
        require(not re.search(pat, text), f"{name}: swapped off-grid denominators")


def check_language(main, supplement):
    """Targeted source checks, not a substitute for editorial review."""
    paper, supp = plain(main), plain(supplement)
    first = re.split(r"\\(?:medskip|newpage|section|end\{abstract\})", main, maxsplit=1)[0]
    require(not re.search(r"0\.5275|0\.5053", first), "move constrained-gap AUC out of abstract")
    for token, context, radius in (
            ("28.31", r"\btm\b|transverse magnetic", 150),
            ("28.31", r"\b48\b", 270), ("4.57", r"joint|polariz|polaris|\bte\b|transverse electric", 210),
            ("47.39", r"\b147\b", 250), ("47.39", r"lower bound|at least|bound from below", 200),
            ("46.90", r"m143", 280), ("46.90", r"m111", 280),
            ("46.88", r"tipper|vertical magnetic", 320),
            ("0.5275", r"gap.lock|forced.gap|constrain.{0,30}gap|resistive gap|"
                       r"impos\w* (?:the |a )?gap|gap (?:constraint|insertion)", 600),
            ("0.5053", r"same.seed|different.seed|cross.seed|excluding|unpaired", 220)):
        hits = re.finditer(r"\b"+re.escape(token)+r"\b", paper)
        require(any(re.search(context, paper[max(0, m.start()-radius):m.end()+radius]) for m in hits),
                f"manuscript: {token} missing or not linked to {context}")
    for name, text in (("manuscript", paper), ("supplement", supp)):
        check_denominators(text, name)
        for clause in re.split(r"(?<=[.!?;])\s+|\s*&\s*(?=[a-z])", text):
            if re.search(r"\b46\.90\b", clause):
                conflation = (r"(?:147.{0,55}(?:bound|risk|error)|(?:catalogue|library|catalog)"
                               r".{0,32}(?:bound|risk|error)).{0,32}46\.90|46\.90.{0,52}"
                               r"(?:catalogue.wide|147.model (?:bound|risk|error))|46\.90-49\.98")
                unnamed = re.search(r"\b147\b|catalog(?:ue)?|library", clause) and not re.search(
                    r"m143|m111|pair|two (?:models|sections)|weak.seam", clause)
                require(not unnamed and not re.search(conflation, clause),
                        f"{name}: pair vs catalogue: {clause[:220]}")
            if re.search(r"umatilla|observed profile|field (?:test|data|profile)", clause):
                claim = re.search(r"(?:independent(?:ly)? (?:accuracy |ground.truth )?validat"
                                  r"|ground.truth (?:accuracy )?validat"
                                  r"|validates? (?:accuracy|the synthetic|connectivity)"
                                  r"|provides? (?:a |known )?ground truth|confirms? (?:the )?absence"
                                  r"|proves? (?:there is )?no (?:conductive )?bridge)", clause)
                if claim:
                    require(re.search(r"\b(?:not|no|neither|nor|without|cannot|never|lacks?)\b",
                                      clause[max(0, claim.start()-95):claim.start()]),
                            f"{name}: unsupported validation claim: {clause[:220]}")
            if re.search(r"\b0\.(?:5275|5053)\b", clause):
                general = re.search(r"(?:across|for|of) (?:all|every|any) (?:the )?inversions?", clause)
                if general:
                    require(re.search(r"\b(?:not|no|neither|nor|cannot|never)\b",
                                      clause[max(0, general.start()-65):general.start()]),
                            f"{name}: forced-gap score generalized to all inversions")
    for pattern, message in (
            (r"\b10\s*(?:-|to)\s*15\s*km", "synthetic 10–15 km"),
            (r"\b3\.4\s*(?:-|to)\s*4\.5\s*km", "local 3.4–4.5 km"),
            (r"umatilla", "Umatilla"),
            (r"(?:same|this|observed|single|itself).{0,65}(?:profile|survey)|"
             r"(?:profile|survey).{0,55}(?:itself|same)", "same-profile target selection"),
            (r"(?:no|not|neither|without|lacks?|unknown|unavailable|cannot).{0,90}"
             r"(?:ground.truth|true connectivity|known (?:connectivity|path|labels)|truth label|"
             r"independent (?:connectivity|path) label|"
             r"independent.{0,20}validat)|(?:ground truth|true connectivity|connectivity truth|"
             r"connectivity label).{0,45}(?:unknown|unavailable|not known)", "no field truth")):
        require(re.search(pattern, paper), "manuscript: missing scope qualification: "+message)
    # A negation in a preceding sentence (e.g. "no known field label") is not
    # a qualification of a positive assertion about hydraulic connectivity.
    require(any(re.search(r"fluid|hydraulic|permeab", line)
                and re.search(r"(?:\bnot\b|never|\bno\b|neither|cannot|doesn.t|distinct from|"
                              r"different from|insufficient|without|does not follow)", line)
                for line in re.split(r"(?<=[.!?])\s+", paper)),
            "manuscript: explicitly distinguish electrical and hydraulic connectivity")


def check_documents(project_dir, tables_dir, highlights):
    lengths = check_highlights(highlights)
    main = tex_source(project_dir / "manuscript.tex")
    supp = tex_source(project_dir / "validation.tex")
    # review.tex derives BOTH the filename and the label from the second
    # argument to \fig. The Wave 4 basename points to a different, frozen PDF.
    macro = re.search(r"\\fig\s*\{[^}]*\}\s*\{fig12\}", main)
    direct = re.search(r"\\includegraphics(?:\[[^\]]*\])?\s*\{(?:[^{}]*/)?fig12(?:\.pdf)?\}", main)
    require(macro or direct, "manuscript.tex: include figures/fig12.pdf, not the archived figure")
    if macro:
        require(r"\ref{fig:fig_field_and_3d_blind}" not in main,
                "manuscript.tex: update the old figure references to fig:fig12")
    fragments = {Path(name).stem: tex_source(tables_dir / name) for name in TABLE_FILES}
    def expand(m):
        stem = Path(m[1]).stem
        return fragments.get(stem, m[0])
    supp = re.sub(r"\\input\s*\{([^}]+)\}", expand, supp)
    for number, label in ((17, "multistart"), (18, "mesh3d")):
        mark = "tab:"+label
        require(supp.count(r"\label{"+mark+"}") == 1, f"validation.tex: missing/duplicate S{number}")
        require(mark in main or re.search(rf"\bS{number}\b", main),
                f"manuscript.tex: no cross-reference to S{number}")
    require("multi-start convergence and inversion stability" in plain(supp)
            and "mesh sensitivity of three-dimensional blind tests" in plain(supp),
            "validation.tex: S17/S18 captions are missing")
    require(supp.index(r"\label{tab:multistart}") < supp.index(r"\label{tab:mesh3d}"),
            "S17/S18 table ordering")
    check_language(main, supp)
    key = read_json(tables_dir / "wave5_key_numbers.json")
    abstract = plain(re.split(r"\\(?:medskip|newpage|section|end\{abstract\})", main, maxsplit=1)[0])
    if not key["l2_irls_sign_reversal_stable"]:
        require(not re.search(r"sign (?:change|reversal)|revers(?:al|es?).{0,40}(?:fit|ranking)|"
                              r"(?:fit|ranking|preference).{0,40}revers", abstract),
                "abstract: unsupported across-start reversal")
    if key["n_adequate"]:
        require(not re.search(r"(?:none of (?:the )?18 fits|all 18 fits (?:fail|exceed))", abstract),
                "abstract: stale absolute-fit result")
    if key["any_iteration_limit_remaining"]:
        require(not re.search(r"all (?:18 )?(?:fits|inversions|runs) (?:have )?converged", plain(main)),
                "manuscript: reaching the iteration cap is not convergence")
    return dict(highlight_lengths=lengths, checked_tables=["S17", "S18"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-dir", type=Path, default=PROJECT)
    ap.add_argument("--baseline-release", type=Path, default=RELEASE)
    ap.add_argument("--data-dir", type=Path, help="optional separate staged Wave 5 data directory")
    ap.add_argument("--tables-dir", type=Path, default=TABLES)
    ap.add_argument("--highlights", type=Path, help="revised Highlights.txt (defaults to project root)")
    ap.add_argument("--preview", type=Path, default=DEFAULT_PREVIEW)
    ap.add_argument("--data-only", action="store_true", help="skip manuscript/highlights checks")
    ap.add_argument("--stored-only", action="store_true", help="skip fresh forward solves")
    ap.add_argument("--baseline-only", action="store_true", help="only verify preserved Wave 4 files")
    args = ap.parse_args()
    baseline = args.project_dir / "data"
    data = args.data_dir or baseline
    print("PASS baseline", json.dumps(check_baseline(baseline, args.baseline_release)), flush=True)
    if args.baseline_only:
        return
    print("PASS stored data", json.dumps(verify_data(data, baseline, args.tables_dir)), flush=True)
    if not args.data_only:
        print("PASS figure", json.dumps(check_figure(args.tables_dir,
              (args.project_dir / "figures" / "fig12.pdf").read_bytes(), args.preview.read_bytes())))
        highlights = args.highlights or args.project_dir / "Highlights.txt"
        print("PASS documents", json.dumps(check_documents(args.project_dir, args.tables_dir, highlights)))
    if not args.stored_only:
        print("PASS fresh forward", json.dumps(verify_forward(data, baseline)), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, AssertionError, OSError, RuntimeError, TypeError) as exc:
        sys.exit(f"Wave 5 verification failed: {type(exc).__name__}: {exc}")
