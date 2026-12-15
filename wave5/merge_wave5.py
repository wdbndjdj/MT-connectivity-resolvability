#!/usr/bin/env python3
"""Merge the six Wave 5 shards without rerunning the inversions or 3-D solves.

python -B wave5/merge_wave5.py --selftest   # synthetic, RAM only
python -B wave5/merge_wave5.py --dry-run    # real inputs, RAM only
python -B wave5/merge_wave5.py              # verify, then publish

All paths are relative to this script. The original Wave 4 data are *inputs*.
Manuscript integration is separate: run verify_wave5.py after editing the text.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile

sys.dont_write_bytecode = True
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_var] = "1"

HERE = Path(__file__).resolve().parent
STANDALONE = (HERE.parent / "field_profile_demo.py").is_file()
ROOT = HERE.parent if STANDALONE else HERE.parents[1]
REPO = ROOT if STANDALONE else (ROOT / "MT-connectivity-GJI")
SHARDS = (HERE / "shards") if STANDALONE else HERE
DATA = REPO / "data"
TABLES = HERE / "generated_tables"
PREVIEW_PATH = (HERE / "fig12_preview.png") if STANDALONE else (HERE.parent / "fig12_preview.png")
sys.path[:0] = [str(HERE), str(REPO)]

import numpy as np
import scipy
import field_profile_demo as fpd
import wave4_3d_blind as blind

# These are contracts, not inferred from whatever files happen to be present.
UMA = {"reported": ((0, 0), (0, 1)), "5pct": ((1, 0), (1, 1)),
       "10pct_L2": ((2, 0),), "10pct_IRLS": ((2, 1),)}
PARTS = {"part1": (12, 13, 14), "part2": (15, 16)}
STEMS = tuple("uma_" + k for k in UMA) + tuple("fine3d_" + k for k in PARTS)
STARTS = ("halfspace_100", "wave4_free", "wave4_conn_unconstrained", "wave4_disconn_unconstrained")
SHORT = ("free", "conn", "disconn")
SELECT = ("selected_best_free_run_id", "selected_conn_run_id", "selected_disconn_run_id")
STOPS = {"stationary": "P", "stable_objective_and_wrms": "S", "iteration_limit": "L"}
MASKS = ("roi", "anchors", "link", "barrier")
CONFIG = dict(max_steps=240, step_tol=1.e-5, pg_tol=1.e-5, tv_eps=.05, j_consistency_tol=1.e-6,
              masks_source="data/umatilla_profile_models.npz", **{"lambda": 4.})
CAPACITY = CONFIG["max_steps"] + 1
J_TOL = CONFIG["j_consistency_tol"]
RUN_COLS = ("error_model regularizer init_label constraint phase steps stop_reason final_pg "
            "final_j final_wrms delta_wrms verdict").split()
EXTRA = ("j_free j_conn j_disconn pg_free pg_conn pg_disconn best_free_init closure_rounds "
         "j_free_le_min_constrained sign_stable_across_starts").split()
REFINED = ("wrms_free", "wrms_conn", "wrms_disconn", "delta_wrms", "delta_chi2", "verdict")
CONTROL = ("central_M000_M013", 0, 13, 0.)
CHANNELS = ("TE", "TM")
GRID = dict(name="fine", m=4, extent_km=120., air_Sm=1.e-8)
METRICS = dict(miss="miss", false_bridge="false", forced_error="forced", abstain95="abstain",
               error_if_issued="error_if_issued", issued="issued", wrong_and_issued="wrong_and_issued")
MODELS = "wave5_umatilla_profile_models.npz"
DEMO = "wave5_umatilla_profile_demo.csv"
MULTI = "wave5_umatilla_multistart.csv"
SUMMARY = "wave5_umatilla_summary.json"
FINE = "wave5_3d_fine_h1"


def require(test, msg):
    if not test:
        raise ValueError(msg)


def same(value, expected, key, *, atol=1.e-12, rtol=0.):
    if isinstance(expected, (str, bool, np.bool_)):
        ok = value == expected
    else:
        ok = math.isclose(float(value), float(expected), abs_tol=atol, rel_tol=rtol)
    require(ok, f"{key}: got {value!r}, expected {expected!r}")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(obj):
    return (json.dumps(obj, default=fpd.as_json, ensure_ascii=False, allow_nan=False,
                       sort_keys=True, indent=2) + "\n").encode("utf-8")


def decode(raw):
    def unique(pairs):
        d = dict(pairs)
        require(len(d) == len(pairs), "duplicate JSON key")
        return d
    obj = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique)
    # Also rejects non-standard NaN/Infinity and exponential overflow (e.g. 1e999).
    json.dumps(obj, allow_nan=False)
    return obj


def pack(arrays):
    out = io.BytesIO()
    np.savez_compressed(out, **{k: arrays[k] for k in sorted(arrays)})
    return out.getvalue()


def unpack(raw):
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        require(len(z.files) == len(set(z.files)), "duplicate NPZ keys")
        arrays = dict(z)
    for k, a in arrays.items():
        require(a.dtype.kind in "buifcUS", f"{k}: unsafe dtype {a.dtype}")
        if a.dtype.kind in "fc":
            require(np.isfinite(a).all(), f"{k}: non-finite data")
    return arrays


def csv_bytes(rows, columns=None):
    f = io.StringIO(newline="")
    fields = list(rows[0] if columns is None else columns)
    writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        require(row.keys() == set(fields), f"wrong CSV fields: {row.keys() ^ set(fields)}")
        writer.writerow(row)
    return f.getvalue().encode("utf-8")


class MemoryDir:
    """Read-only path interface for the verifier and figure, before committing any file."""
    def __init__(self, files, name=""):
        self.files, self.name = files, name

    def __truediv__(self, name):
        return MemoryDir(self.files, str(name))

    def __str__(self):
        return "memory:/" + self.name

    def is_file(self):
        return self.name in self.files

    exists = is_file

    def read_bytes(self):
        return self.files[self.name]

    def read_text(self, encoding="utf-8", **kwargs):
        return self.read_bytes().decode(encoding, **kwargs)

    def open(self, mode="r", encoding="utf-8", newline=None, **kwargs):
        require(mode in ("r", "rt", "rb"), "memory stage is read only")
        if mode == "rb":
            return io.BytesIO(self.read_bytes())
        return io.StringIO(self.read_text(encoding), newline=newline)


def load_shards(source):
    names = [stem + ext for stem in STEMS for ext in (".json", ".npz")]
    missing = [n for n in names if not (source / n).is_file()]
    require(not missing, "waiting for shard files: " + ", ".join(missing))
    packets, hashes = {}, {}
    for stem in STEMS:
        raw, blob = [(source / (stem + ext)).read_bytes() for ext in (".json", ".npz")]
        hashes[stem + ".json"], hashes[stem + ".npz"] = digest(raw), digest(blob)
        doc = decode(raw)
        require(doc["shard"] == stem.split("_", 1)[1], f"{stem}: incorrect shard tag")
        require(doc["command"] and all(doc["environment"][k] for k in ("python", "numpy", "scipy")),
                f"{stem}: missing provenance")
        packets[stem] = doc, unpack(blob)
    return packets, hashes


def check_run(run, arrays, label, a, err):
    """Reject lost iterations, mismatched prefixes, and inconsistent endpoints."""
    n, key = run["steps"], run["npz_key"]
    require(isinstance(n, int) and 0 <= n < CAPACITY, f"{label}: bad step count {n}")
    stop = run["stop_reason"]
    require(stop in STOPS and (stop != "iteration_limit" or n == CAPACITY - 1),
            f"{label}: inconsistent stop reason")
    require(run["constraint"] in fpd.CASES and run["init_label"], f"{label}: invalid fit")
    phases = (("multistart_free", "closure_free") if run["constraint"] == "free"
              else ("final_constrained", "start_constrained_check"))
    require(run["phase"] in phases, f"{label}: phase/constraint mismatch")
    m, y, t = (arrays[key + "__" + suffix] for suffix in ("log_rho", "predicted", "trace"))
    for v, shape in ((m, (15, 26)), (y, (2, 20, 8, 2)), (t, (n + 1, len(fpd.TRACE)))):
        require(v.shape == shape and v.dtype == np.float64,
                f"{label}: expected float64 {shape}, got {v.dtype} {v.shape}")
    require(np.array_equal(t[:, 0], np.arange(n + 1)) and np.all(np.diff(t[:, 2]) < 0.),
            f"{label}: missing step or non-decreasing J")
    for i, metric in enumerate(("final_wrms", "final_j", "final_pg"), 1):
        same(run[metric], t[-1, i], f"{label}: {metric}", rtol=1.e-12)
    require((t[-1, 3] < CONFIG["pg_tol"]) == (stop == "stationary"), f"{label}: PG/stop")
    if "replay_abs_wrms_error" not in run:
        run["replay_abs_wrms_error"] = run["abs_wrms_replay_error"]
    replay = run["replay_abs_wrms_error"]
    require(0 <= replay < 1.e-12 and run.get("abs_wrms_replay_error", replay) == replay,
            f"{label}: WRMS replay error {replay}")
    r = fpd.residual(y, a, err)
    chi = float(np.sum(r*r))
    require(abs(math.sqrt(chi / r.size) - t[-1, 1]) < 1.e-12, f"{label}: residual replay")
    same(run["final_chi2"], chi, f"{label}: chi2", rtol=1.e-12)
    for mode, score in zip(("te", "tm"), np.sqrt(np.mean(r*r, axis=(1, 2)))):
        same(run["wrms_" + mode], score, f"{label}: {mode}", rtol=1.e-12)
    same(run["bottleneck_ohm_m"], fpd.bottleneck(m, a), f"{label}: path", rtol=1.e-12)
    require(run["runtime_s"] >= 0 and run["bottleneck_ohm_m"] > 0, f"{label}: invalid diagnostics")
    return m, y, t


def sign_audit(g, runs, best):
    """Never promote an unaudited distinct solution, a zero or a reversal to 'stable'."""
    initial = {r["init_label"]: r for r in runs if r["phase"] == "multistart_free"}
    require(set(STARTS) <= set(initial), "four canonical unconstrained starts are required")
    checked, used = {}, {g[k] for k in SELECT}
    for item in g["per_start_sign_audit"]:
        label = item["init_label"]
        require(label in initial and label not in checked, f"unmatched/duplicate start {label}")
        free = initial[label]
        triple = [free["run_id"]]
        for metric in ("j", "wrms"):
            same(item["free_" + metric], free["final_" + metric], label, rtol=1.e-10)
        for short, constraint, selector in zip(SHORT[1:], fpd.CASES[1:], SELECT[1:]):
            matches = [r for r in runs if r["constraint"] == constraint and all(
                math.isclose(r["final_" + k], item[short + "_" + k], rel_tol=1.e-10, abs_tol=1.e-10)
                for k in ("wrms", "j"))]
            require(matches, f"{label}: no archived {constraint} endpoint for sign audit")
            # IDs are group-local. Producers may call the winning pair "best_free"
            # and reuse it; never use this label alone to identify a comparison.
            if free["run_id"] == best["run_id"]:
                require(g[selector] in {r["run_id"] for r in matches}, f"{label}: selected pair mismatch")
                chosen = g[selector]
            else:
                chosen = min(matches, key=lambda r: (r["init_label"] != label, r["run_id"] in used,
                                                     abs(r["final_j"]-item[short+"_j"])))["run_id"]
            used.add(chosen)
            triple.append(chosen)
        item["paired_run_ids"] = triple
        d = item["disconn_wrms"] - item["conn_wrms"]
        same(item["delta_wrms"], d, f"{label}: D-C")
        checked[label] = d
    final = g["gate_metrics"]["delta_wrms"]
    if best["phase"] == "multistart_free":
        checked.setdefault(best["init_label"], final)
    # All four independent checks must be documented to claim robustness. If
    # the shard only reports a subset, preserve that as unknown, not success.
    signs = {k: int(np.sign(checked[k])) if k in checked else None for k in initial}
    complete = all(v is not None for v in signs.values())
    stable = complete and final != 0 and all(v == np.sign(final) for v in signs.values())
    g.update(start_signs=signs, start_deltas=checked, sign_audit_complete=complete,
             sign_stable_across_starts=bool(stable))
    return bool(stable)


def compare_runs(g, ids, predictions, a):
    """Attach D-C and the two-gate decision to *matched* free/C/D triples."""
    links = {}
    def link(triple, scope):
        metrics = fpd.gate_metrics([predictions[ids[k]] for k in triple], a, g["error_idx"])
        pair = dict(comparison_run_ids=triple, comparison_scope=scope,
                    delta_wrms=metrics["delta_wrms"], verdict=metrics["verdict"])
        for rid in triple:
            links.setdefault(rid, pair)
        return pair

    selected = link([g[k] for k in SELECT], "selected")
    for check in g["per_start_sign_audit"]:
        paired = link(check["paired_run_ids"], "paired_start")
        same(check["delta_wrms"], paired["delta_wrms"], "paired prediction D-C")
        check["verdict"] = paired["verdict"]
    runs = g["runs"]
    for ix, free in enumerate(runs):
        if free["phase"] != "closure_free" or free["run_id"] in links:
            continue
        # An intermediate release may precede a further release. All four
        # producers log its two refits together before starting the next round.
        triple = runs[ix:ix+3]
        if (tuple(r["constraint"] for r in triple) == fpd.CASES
                and all(r["run_id"] not in links for r in triple)
                and triple[1]["init_label"] == triple[2]["init_label"]
                and (triple[1]["init_label"] == "best_free"
                     or triple[1]["init_label"].startswith("closure_"))):
            link([r["run_id"] for r in triple], "closure_refit")
    for r in runs:
        # A free start without paired refits gets no invented individual
        # decision. Explicitly retain the group's final comparison as context.
        r.update(links.get(r["run_id"], {**selected, "comparison_scope": "selected_group_only"}))


def check_baseline_group(group, a, pair):
    """These are the old fits, never substitutes for missing Wave 5 runs."""
    b = group["wave4_baseline"]
    for c, name in enumerate(SHORT):
        idx = pair + (c,)
        n = int(a["steps"][idx])
        last = a["trace"][idx][n]
        for k, expected in (("steps", n), ("wrms", last[1]), ("j", last[2]), ("pg", last[3]),
                            ("stop", str(a["stop_reason"][idx]))):
            same(b[k + "_" + name], expected, f"Wave 4 {pair}/{name} {k}", atol=1.e-7, rtol=1.e-9)
    same(b["delta_wrms"], b["wrms_disconn"] - b["wrms_conn"], "baseline delta")


def group_record(g, a, chosen, traces, pred):
    e = g["error_idx"]
    free, conn, disconn = chosen
    gap = free["final_j"] - min(conn["final_j"], disconn["final_j"])
    same(g["j_free_minus_min_constrained"], gap, "selected J gap", atol=1.e-9)
    ok = gap <= J_TOL
    require(g["j_free_le_min_constrained"] is ok, "selected J flag contradicts signed gap")
    require(free["final_j"] <= min(r["final_j"] for r in g["runs"]
                                  if r["constraint"] == "free") + 1.e-9, "not minimum-J free run")
    require(g["closure_rounds"] == sum(r["phase"] == "closure_free" for r in g["runs"]),
            "missing closure trajectory")
    metrics = fpd.gate_metrics(pred, a, e)
    for key, value in metrics.items():
        same(g["gate_metrics"][key], value, f"{g['error_model']}/{g['regularizer']} {key}",
             atol=5.e-8 if "chi2" in key else 1.e-12)
    stable = sign_audit(g, g["runs"], free)
    row = dict(error_model=g["error_model"], regularizer=g["regularizer"],
               floor_ln_rho=fpd.FLOORS[e, 0], floor_phase_deg=fpd.FLOORS[e, 1],
               lambda_raw=fpd.LAMBDA * fpd.weight_scale(a, e), **metrics)
    for short, fit in zip(SHORT, chosen):
        for k, src in (("bottleneck_ohm_m", "bottleneck_ohm_m"), ("steps", "steps"),
                       ("stop", "stop_reason"), ("abs_wrms_replay_error", "replay_abs_wrms_error")):
            row[k + "_" + short] = fit[src]
    c, d = (t[-5:, 1] for t in traces[1:])
    # Keep the Wave 4 diagnostic's historical 1e-7; the explicit Wave 5 test uses 1e-6.
    row.update(delta_tail_min=d.min() - c.max(), delta_tail_max=d.max() - c.min(),
               free_objective_above_constrained=gap > 1.e-7)
    ref = g["refined_check"]
    row.update({"refined_" + k: ref["refined_" + k] for k in REFINED})
    same(ref["refined_delta_wrms"], ref["refined_wrms_disconn"] - ref["refined_wrms_conn"],
         "refined D-C")
    same(ref["refined_delta_chi2"], metrics["n_data"] * (ref["refined_wrms_disconn"]**2
         - ref["refined_wrms_conn"]**2), "refined chi2 contrast", atol=1.e-7)
    for k in ("j", "pg"):
        row.update({k + "_" + short: r["final_" + k] for short, r in zip(SHORT, chosen)})
    row.update(best_free_init=free["init_label"], closure_rounds=g["closure_rounds"],
               j_free_le_min_constrained=ok, sign_stable_across_starts=stable)
    return row


def merge_uma(packets, baseline):
    """Use case indices [error, penalty, hypothesis] and a disjoint global run axis."""
    require(tuple(baseline["trace_columns"]) == fpd.TRACE and
            tuple(baseline["error_models"]) == fpd.ERRORS and
            tuple(baseline["regularizers"]) == fpd.PENALTIES and
            tuple(baseline["hypotheses"]) == fpd.CASES, "Wave 4 axis mismatch")
    require(baseline["mask"].sum() == 150, "expected 600 observed scalars")
    groups, demo, multi, flat, group_ids = [], [], [], [], []
    selected = np.full((3, 2, 3), -1, dtype=int)
    models, predictions, traces, comparisons = [], [], [], []
    for tag, expected in UMA.items():
        meta, arrays = packets["uma_" + tag]
        for k, value in CONFIG.items():
            if k == "masks_source":
                require(str(meta["config"][k]).endswith("data/umatilla_profile_models.npz"),
                        f"{tag}/{k}: unexpected masks_source {meta['config'][k]!r}")
            else:
                same(meta["config"][k], value, f"{tag}/{k}", atol=0.)
        by_group = {(g["error_idx"], g["reg_idx"]): g for g in meta["groups"]}
        require(len(meta["groups"]) == len(expected) and set(by_group) == set(expected),
                f"{tag}: missing, duplicate or misplaced group")
        used = set()
        for pair in expected:
            e, p = pair
            g = by_group[pair]
            require((g["error_model"], g["regularizer"]) == (fpd.ERRORS[e], fpd.PENALTIES[p]),
                    f"{tag}: group axis mismatch")
            check_baseline_group(g, baseline, pair)
            g["source_shard"] = tag
            groups.append(g)
            ids = {}
            for r in g["runs"]:
                rid, key = r["run_id"], r["npz_key"]
                label = f"{tag}/{p}/{rid}"
                require(rid and rid not in ids and key and key not in used, label + ": duplicate key")
                used.add(key)
                m, y, t = check_run(r, arrays, label, baseline, e)
                ids[rid] = len(flat)
                flat.append(r)
                group_ids.append(pair)
                models.append(m)
                predictions.append(y)
                traces.append(t)
            indices = [ids[g[key]] for key in SELECT]
            selected[pair] = indices
            chosen = [flat[i] for i in indices]
            require(tuple(r["constraint"] for r in chosen) == fpd.CASES, f"{tag}: invalid selection")
            row = group_record(g, baseline, chosen, [traces[i] for i in indices],
                               [predictions[i] for i in indices])
            demo.append(row)
            compare_runs(g, ids, predictions, baseline)
            for r in g["runs"]:
                comparisons.append([ids[rid] for rid in r["comparison_run_ids"]])
                multi.append({k: r[k] if k in RUN_COLS[2:] else row[k] for k in RUN_COLS})
        expected_keys = {key + "__" + suffix for key in used for suffix in ("log_rho", "predicted", "trace")}
        require(expected_keys == set(arrays), f"{tag}: missing or unreferenced run data")

    history = np.zeros((len(flat), CAPACITY, len(fpd.TRACE)), dtype=np.float64)
    for t, pad in zip(traces, history):
        pad[:len(t)] = t
    # A valid trace always includes step zero. Padded zeros are not a stop marker.
    out = dict(baseline)
    out.update(multistart_trace=history, multistart_group=np.asarray(group_ids),
               multistart_log_rho=np.stack(models), multistart_predicted=np.stack(predictions),
               multistart_comparison_index=np.asarray(comparisons),
               selected_run_index=selected)
    for field in ("steps", "run_id", "constraint", "phase", "init_label", "stop_reason",
                  "final_j", "final_pg", "final_wrms", "replay_abs_wrms_error",
                  "comparison_scope", "delta_wrms", "verdict"):
        key = "status" if field == "stop_reason" else field
        out["multistart_" + key] = np.array([r[field] for r in flat])
    for k in ("trace", "steps", "stop_reason", "log_rho", "predicted"):
        out[k] = out["multistart_" + ("status" if k == "stop_reason" else k)][selected]
    out["rho_ohm_m"] = np.exp(out["log_rho"])
    return groups, demo, multi, out


def replay_selected(a, demo):
    """Re-solve the 18 fixed models at both resolutions; never reselect the target."""
    from concurrent.futures import ThreadPoolExecutor
    engine = fpd.ProfileEngine(a["stations_km"], a["periods_s"])
    fine = fpd.ProfileEngine(engine.sites, engine.periods, level=2)
    a["refined_predicted"] = np.empty_like(a["predicted"])
    masks = {k: a[k] for k in MASKS}
    replays = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for pos, row in enumerate(demo):
            pair = divmod(pos, 2)
            solutions, doubled = [], []
            for case in range(3):
                idx = pair + (case,)
                y, info = fpd.check_model(engine, a, a, masks, idx, pool)
                require(info["abs_wrms_replay_error"] < 1.e-12, f"{idx}: fresh forward WRMS mismatch")
                same(info["bottleneck_ohm_m"], row["bottleneck_ohm_m_" + SHORT[case]], f"{idx}: path")
                solutions.append(y)
                doubled.append(fine.forward(a["log_rho"][idx], pool=pool)[0])
                a["refined_predicted"][idx] = doubled[-1]
                # check_model calls the numeric R(m) "regularizer"; the group key
                # of that name must instead stay the L2/L1_IRLS identifier.
                info["penalty_value"] = info.pop("regularizer")
                replays.append(dict(error_model=row["error_model"], regularizer=row["regularizer"],
                                    constraint=fpd.CASES[case], **info))
            standard = fpd.gate_metrics(solutions, a, pair[0])
            refined = fpd.gate_metrics(doubled, a, pair[0])
            for key in REFINED:
                tol = 5.e-8 if "chi2" in key else 1.e-12
                same(row[key], standard[key], f"{pair}: replay {key}", atol=tol)
                same(row["refined_" + key], refined[key], f"{pair}: refined {key}", atol=tol)
    return replays


def expected_ids(z, key, expected):
    require(z[key].dtype.kind in "iu" and np.array_equal(z[key], expected), f"invalid axis: {key}")


def join_fine(packets, archived):
    """Recheck complete solve coverage and the bias-corrected controls, by period."""
    result = dict(model_ids=np.array(blind.IDS), offset_model_ids=np.array([0, 13]),
                  period_indices=np.array(blind.PERIOD_INDICES))
    names = [line + "_" + mode for line in ("centre", "offset") for mode in CHANNELS]
    columns = {name: [] for name in names}
    solves, offsets, checks = [], [], []
    for part, indices in PARTS.items():
        doc, z = packets["fine3d_" + part]
        for k, value in GRID.items():
            same(doc["grid"][k], value, f"{part}: grid {k}", atol=0.)
        require(doc["period_indices"] == list(indices) and doc["model_ids"] == blind.IDS and
                doc["aspect"] == 1. and doc["length_km"] == 20., f"{part}: changed design")
        expected_ids(z, "period_indices", indices)
        expected_ids(z, "model_ids", blind.IDS)
        expected_ids(z, "offset_model_ids", [0, 13])
        require(len(doc["periods_s"]) == len(indices), "unexpected period count")
        for p, t in zip(indices, doc["periods_s"]):
            same(t, blind.periods[p], f"{part}: period {p}")
        for name in names:
            v = z[name]
            size = 2 if name.startswith("offset") else len(blind.IDS)
            require(v.dtype == np.float64 and v.shape == (len(indices), size, 12, 2),
                    f"{part}: invalid {name} shape/type")
            require(np.array_equal(v, v[:, :, ::-1]) and np.max(abs(v[..., 1])) < 90,
                    f"{part}: {name} invalid mirrored station response or phase")
            columns[name].append(v)
        keys = {(p, i, mode) for p in indices for i in blind.IDS for mode in CHANNELS}
        ports = {(p, i) for p in indices for i in (0, 13)}
        for records, expected, target in ((doc["solves"], keys, solves),
                                          (doc["offset_checks"], ports, offsets)):
            for s in records:
                p, i = s["period_idx"], s["model_idx"]
                key = (p, i, s["mode"]) if target is solves else (p, i)
                require(key in expected and s["model_id"] == f"M{i:03d}", f"{part}: invalid/duplicate {key}")
                expected.remove(key)
                same(s["period_s"], blind.periods[p], f"{part}: {key} period")
                if target is solves:
                    require(0 <= s["residual"] < 1.e-6 and 0 <= s["centre_check_rel_err"] < 1.e-10,
                            f"{part}: solve {key} outside tolerance")
                else:
                    require(1 <= s["tensor_cond"] < 1.e3, f"{part}: ill-conditioned tensor")
                target.append(s)
            require(not expected, f"{part}: missing solves or offset checks: {sorted(expected)}")
        errors = []
        for mode in CHANNELS:
            for j, i in enumerate((0, 13)):
                actual = z["centre_" + mode][:, blind.IDS.index(i)]
                reference = archived[mode, 20.][j][[p - 12 for p in indices]]
                errors.append((actual - reference) / blind.fv.SIG)
        diff = np.stack(errors)
        dev = float(np.max(np.abs(diff)))
        require(dev < 1.e-7 and diff.size == doc["archive_checks"]["compared_scalars"] and
                0 <= doc["archive_checks"]["max_abs_diff_sigma"] < 1.e-7,
                f"{part}: fine archive mismatch ({dev:.5g} sigma)")
        same(doc["archive_checks"]["max_abs_diff_sigma"], dev, f"{part}: archive difference")
        checks.append(dict(shard=part, compared_scalars=diff.size, max_abs_diff_sigma=dev))
    require(tuple(i for group in PARTS.values() for i in group) == tuple(blind.PERIOD_INDICES),
            "unexpected period band")
    result.update({k: np.concatenate(v, axis=0) for k, v in columns.items()})
    solves.sort(key=lambda s: (s["period_idx"], s["model_idx"], s["mode"]))
    offsets.sort(key=lambda s: (s["period_idx"], s["model_idx"]))
    summary = dict(grid=GRID, aspect=1., length_km=20., period_indices=list(blind.PERIOD_INDICES),
                   periods_s=blind.BAND, model_ids=blind.IDS, stations_km=blind.stations,
                   sigma=blind.fv.SIG, solves=solves, offset_checks=offsets,
                   max_residual=max(s["residual"] for s in solves),
                   archive_checks=dict(compared_scalars=sum(c["compared_scalars"] for c in checks),
                                       max_abs_diff_sigma=max(c["max_abs_diff_sigma"] for c in checks),
                                       by_part=checks))
    return result, summary


def read_base():
    rows = [r for r in blind.read_csv(DATA / "wave4_3d_blind.csv")
            if r["grid"] == "base" and float(r["aspect"]) == 1.]
    # The thirteenth row is a control in the Wave 4 JSON, not a CSV scenario.
    prior = decode((DATA / "wave4_3d_summary.json").read_bytes())["finite_strike"]
    rows += [r for r in prior["central_pair_joint_control"] if float(r["aspect"]) == 1.]
    require(len(rows) == 13, "expected twelve base rows plus the archived central control")
    return {(r["scenario"], r["mode"]): r for r in rows}


def evaluate_fine(z, summary, base, templates, anchor_error):
    require(0 <= anchor_error < 1.e-7, "independent TE templates disagree with archived anchors")
    for mode in CHANNELS:
        z["template_" + mode] = np.stack([templates[i, mode] for i in blind.IDS], axis=1)
    def responses(line, ids):
        return {(int(i), m): z[line + "_" + m][:, j] for m in CHANNELS for j, i in enumerate(ids)}
    centre = responses("centre", z["model_ids"])
    offset = responses("offset", z["offset_model_ids"])
    pairs = [(s, m) for s in blind.SCENARIOS for m in blind.MODES] + [(CONTROL, "Joint")]
    require(set(base) == {(s[0], m) for s, m in pairs}, "bad base H/zt=1 join keys")
    rows = []
    for scenario, mode in pairs:
        truth = offset if scenario[3] else centre
        r = blind.evaluate(scenario, mode, 1., truth, templates, "3D")
        r["grid"] = "fine"  # evaluate() labels every 3-D truth 'base' by default.
        b = base[scenario[0], mode]
        for name in ("truth_source", "templates", "open_id", "bridge_id", "aspect", "y_over_H",
                     "y_km", "n", "half_km", "full_km", "template_d"):
            same(b[name], r[name], f"{scenario[0]}/{mode}: base {name}", atol=1.e-7)
        for name, stem in METRICS.items():
            old, new = float(b[name]), float(r[name])
            require(0 <= old <= 1. and 0 <= new <= 1., "probability outside [0,1]")
            r["base_" + name], r["fine_" + name] = old, new
            r["diff_" + stem + "_pp"] = (new - old) * 100.
        r.update(base_passes_both=int(b["passes_both"]), fine_passes_both=int(r["passes_both"]),
                 conclusion_unchanged=int(b["passes_both"]) == int(r["passes_both"]))
        rows.append(r)
    orders = {}
    for mode in blind.MODES:
        ranked = [r for r in rows if r["mode"] == mode and r["scenario"] != CONTROL[0]]
        orders[mode] = {grid: [r["scenario"] for r in sorted(ranked, key=lambda x: x[grid + "_miss"])]
                        for grid in ("base", "fine")}
        orders[mode]["unchanged"] = orders[mode]["base"] == orders[mode]["fine"]
    for r in rows:
        order = orders[r["mode"]]
        for grid in ("base", "fine"):
            r[grid + "_rank"] = 0 if r["scenario"] == CONTROL[0] else order[grid].index(r["scenario"]) + 1
        r["rank_unchanged"] = r["base_rank"] == r["fine_rank"]
        r["order_unchanged"] = order["unchanged"]
    summary.update(rows=rows, scenario_order=orders, max_te_anchor_difference_sigma=anchor_error,
                   h1_scenario_order_unchanged=orders["Joint"]["unchanged"],
                   all_conclusions_unchanged=all(r["conclusion_unchanged"] for r in rows),
                   definitions=dict(probabilities="fractions; all *_pp are 100 times (fine - base)",
                                    rank="ascending forced miss within mode, excluding rank-0 centre control",
                                    passes_both="both truths: forced error <= 5% and withheld <= 10% each",
                                    templates="Wave 4 independent 2-D templates; fixed across both grids",
                                    control="base: wave4_3d_summary.json finite_strike.central_pair_joint_control",
                                    offset="full-tensor y = H/2 = 5 km; supplied responses already bias corrected"))
    return rows


ERROR_TEX = {"reported": "Reported", "5pct": r"5\% floor", "10pct": r"10\% floor"}
PEN_TEX = {"L2": r"$L_2$", "L1_IRLS": "IRLS"}
START_TEX = dict(zip(STARTS, ("H", r"$F_0$", r"$C_0$", r"$D_0$")))
START_TEX.update(best_free="Best", closure_from_conn=r"$C\to F$", closure_from_disconn=r"$D\to F$")


def verdict_tex(verdict):
    if verdict.startswith("abstain_"):
        return "ABSTAIN"
    return {"conditional_connected_only": "C only", "conditional_disconnected_only": "D only"}[verdict]


def signed(value):
    return "$%+.6f$" % value


def number(value, digits=2, sign=False):
    """Do not print a tiny but nonzero rate as zero, or a rounded zero as a reversal."""
    if value != 0 and (abs(value) < 10.**(-digits) or abs(value) >= 1.e6):
        m, e = format(value, ("+" if sign else "") + ".2e").split("e")
        return r"$%s\times10^{%d}$" % (m, int(e))
    return "$" + format(value, ("+" if sign else "") + f".{digits}f") + "$"


def tex_rows(rows, n):
    require(all(len(row) == n for row in rows), "invalid TeX column count")
    return [" & ".join(row) + r"\\" for row in rows]


def tabular(spec, header, rows):
    return [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + spec + "@{}}", r"\toprule",
            header + r"\\", r"\midrule", *tex_rows(rows, len(spec)), r"\bottomrule", r"\end{tabular*}"]


def field_table(demo, refined=False):
    if refined:
        title = (r"Fixed-model checks on the observed profile. Prime denotes doubled forward "
                 r"resolution, not a new inversion. Both contrasts are disconnected minus "
                 r"connected WRMS, computed before rounding at the selected model parameters.")
        label, spec = "tab:meshfield", "llrrrrr"
        head = (r"Errors & Penalty & $\Delta W$ & $\Delta W'$ & $W'_{\rm free}$ & "
                r"$W'_{\rm C}$ & $W'_{\rm D}$")
    else:
        limit = demo[0]["wrms_limit"]
        count = sum(r["adequate_" + s] for r in demo for s in SHORT)
        title = (r"Observed Umatilla profile. Weighted root-mean-square residual (WRMS) for the "
                 r"selected free, connected (C) and disconnected (D) fits. $\Delta$ is D minus C, "
                 r"computed before rounding. The floors on $\ln\rho_a$ and phase are 0.05 and "
                 r"$1.43^\circ$, or 0.10 and $2.86^\circ$. "
                 + (f"{count} of 18 fits meet the absolute limit of {limit:.6f}." if count else
                    f"All 18 fits exceed the Gate~1 limit of {limit:.6f}."))
        label, spec = "tab:umatilla", "llrrrrl"
        head = r"Errors & Penalty & Free & C & D & $\Delta$WRMS & Verdict"
    rows = []
    for r in demo:
        fields = [ERROR_TEX[r["error_model"]], PEN_TEX[r["regularizer"]]]
        delta = signed(r["delta_wrms"])
        if refined:
            fields += [delta, signed(r["refined_delta_wrms"])]
            fields += ["%.4f" % r["refined_wrms_" + s] for s in SHORT]
        else:
            fields += ["%.4f" % r["wrms_" + s] for s in SHORT]
            fields += [delta, verdict_tex(r["verdict"])]
        rows.append(fields)
    return "\n".join([r"\begin{table}[!htbp]", r"\caption{" + title + "}", r"\label{" + label + "}",
                      r"\centering\small", r"\setlength{\tabcolsep}{3pt}",
                      *tabular(spec, head, rows), r"\end{table}", ""])


def table_s17(groups):
    """One numbered table; plain continuation headings avoid extra float counters/packages."""
    lines = []
    legend = (r"Rows follow run order. Percentages denote error floors. H: 100~\ohm\ half-space; "
              r"$F_0,C_0,D_0$: archived free, connected and disconnected models, released for free "
              r"fitting. On a constrained row these codes refer to the corresponding free endpoint. "
              r"Best: current minimum-$J$ free fit. Arrows denote releases. "
              r"F, C and D: free, connected and disconnected; stars mark the selected triple. "
              r"P: projected gradient (PG) below $10^{-5}$; "
              r"S: two successive relative changes below $10^{-5}$ in both $J$ and WRMS; "
              r"L: 240-step limit, not convergence. $J$ is the regularized objective. Each matched "
              r"triple's verdict and $\Delta W=W_{\rm D}-W_{\rm C}$ appear on its D row; "
              r"only the starred triple supplies the final decision.")
    for group_num, g in enumerate(groups):
        e, p = g["error_model"], g["regularizer"]
        ids = {g[key] for key in SELECT}
        rows = []
        for r in g["runs"]:
            star = r["run_id"] in ids
            last = r["constraint"] == "disconnected" and r["comparison_scope"] != "selected_group_only"
            case = dict(free="F", connected="C", disconnected="D")[r["constraint"]]
            fit = case + (r"$^{*}$" if star else "")
            # Preserve an unfamiliar producer label rather than guessing its origin.
            init = r["init_label"]
            start = START_TEX.get(init)
            if start is None:
                require(all(c.isalnum() or c in "_-" for c in init), f"unsafe start label: {init}")
                start = init.replace("_", r"\_")
            rows.append([ERROR_TEX[e].replace(" floor", ""), PEN_TEX[p], start, fit, str(r["steps"]),
                         STOPS[r["stop_reason"]], number(r["final_pg"], 3), "%.5f" % r["final_j"],
                         "%.5f" % r["final_wrms"], signed(r["delta_wrms"]) if last else "--",
                         verdict_tex(r["verdict"]) if last else "--"])
        # The panel is bounded even for extra releases in a future shard.
        for first in range(0, len(rows), 22):
            lines.append(r"\begin{table}[!htbp]")
            if group_num == 0 and first == 0:
                lines += [r"\caption{Multi-start convergence and inversion stability}",
                          r"\label{tab:multistart}"]
            else:
                lines.append(r"\noindent\textbf{Table~\ref{tab:multistart} (continued).}\par\smallskip")
            lines += [r"\centering\footnotesize", r"\setlength{\tabcolsep}{2pt}",
                      r"\renewcommand{\arraystretch}{1.08}",
                      r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{@{}llllrlrrrrl@{}}",
                      r"\toprule", r"Errors & Penalty & Start & Fit & Steps & Stop & PG & $J$ & WRMS "
                      r"& $\Delta W$ & Verdict\\", r"\midrule", *tex_rows(rows[first:first+22], 11),
                      r"\bottomrule", r"\end{tabular}}", r"\par\smallskip\raggedright\footnotesize"]
            if not group_num and not first:
                lines.append(legend + r"\par\smallskip")
            check = "passes" if g["j_free_le_min_constrained"] else "fails"
            gaps = g["start_deltas"]
            deltas = ", ".join(signed(gaps[k]) if k in gaps else "not tested" for k in STARTS)
            stability = ("stable" if g["sign_stable_across_starts"] else
                         "not stable" if g["sign_audit_complete"] else "not fully tested")
            lines += [r"Selected $J_{\rm F}-\min(J_{\rm C},J_{\rm D})=$ "
                      + number(g["j_free_minus_min_constrained"], 6, True)
                      + f" ({check} the " + r"$10^{-6}$ tolerance; not a global optimality test). "
                      + f"Closure rounds: {g['closure_rounds']}. "
                      + r"Paired $\Delta W$ from H, $F_0$, $C_0$, $D_0$, respectively: "
                      + deltas + f"; sign {stability}.", r"\end{table}", ""]
    return "\n".join(lines)


def table_s18(rows):
    """Rank forced misses, but test the two operational thresholds for each truth separately."""
    def label(row):
        return "Centre" if row["scenario"] == CONTROL[0] else row["scenario"][:2]

    header = (r"Case & Data & Base (\%) & Fine (\%) & $\Delta$ (pp) & Rank B/F & "
              r"Test B/F & Changed?")
    body, companion = [], []
    for mode in blind.MODES:
        for r in (v for v in rows if v["mode"] == mode):
            ranks = "%s/%s" % (r["base_rank"], r["fine_rank"]) if r["base_rank"] else "--"
            test = "/".join("P" if r[k + "_passes_both"] else "F" for k in ("base", "fine"))
            body.append([label(r), mode, number(100*r["base_miss"]), number(100*r["fine_miss"]),
                         number(r["diff_miss_pp"], 2, True), ranks, test,
                         "No" if r["conclusion_unchanged"] else "Yes"])
    for first, second, left, right in (
            ("false_bridge", "forced_error", "False bridge", "Forced error"),
            ("abstain95", "error_if_issued", "Withheld", "Error if issued")):
        extra = []
        for r in (v for v in rows if v["mode"] == "Joint"):
            cells = [label(r)]
            for metric in (first, second):
                cells.extend([number(100*r["base_" + metric]), number(100*r["fine_" + metric]),
                              number(r["diff_" + METRICS[metric] + "_pp"], 2, True)])
            extra.append(cells)
        companion.extend([
            r"\par\smallskip\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}",
            r"\toprule", r" & \multicolumn{3}{c}{" + left + r"} & \multicolumn{3}{c}{" + right + r"}\\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            r"Case & Base (\%) & Fine (\%) & $\Delta$ (pp) & Base (\%) & Fine (\%) & $\Delta$ (pp)\\",
            r"\midrule", *tex_rows(extra, 7), r"\bottomrule", r"\end{tabular*}"])
    joint = [r for r in rows if r["mode"] == "Joint" and r["base_rank"]]
    order = "unchanged" if all(r["rank_unchanged"] for r in joint) else "changed"
    status = ("unchanged in all rows" if all(r["conclusion_unchanged"] for r in rows)
              else "changed in the rows marked Yes")
    return "\n".join([
        r"\begin{table}[!htbp]",
        r"\caption{Mesh sensitivity of three-dimensional blind tests}",
        r"\label{tab:mesh3d}", r"\centering\footnotesize", r"\setlength{\tabcolsep}{2pt}",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\textbf{Forced missed-bridge rates at $H/z_t=1$}\par\smallskip",
        *tabular("llrrrccc", header, body),
        r"\par\medskip\textbf{Joint data at the same aspect ratio}", *companion,
        r"\par\smallskip\raggedright\footnotesize "
        r"The two-dimensional templates are fixed. Differences are fine minus base in percentage "
        r"points (pp), before rounding. The joint scenario order is " + order
        + "; the operational conclusion is " + status + ". "
        r"B/F denotes base/fine. Ranks run from smallest to largest unrounded miss rate within "
        r"each mode. The centred M000--M013 control is not ranked. S1: 1~\ohm\ roof bridge; "
        r"S2: 3~\ohm\ basal bridge; S3: line at $y=H/2$; S4: competing weak seam. "
        r"The test passes (P) only if each truth has forced error at most 5\% and withholding "
        r"at most 10\%; F denotes failure. Changed? refers to this test, not to equality of "
        r"the rates. Withholding rounded to 100\% need not mean zero probability of issue. "
        r"The mesh differences quantify numerical sensitivity, not universal critical values.",
        r"\end{table}", ""])


def headlines(groups, demo, multi, mesh):
    """Machine-readable handoff: distinguish selected fits from the full run ledger."""
    limits = [dict(error_model=r["error_model"], regularizer=r["regularizer"], constraint=case)
              for r in demo for case, short in zip(fpd.CASES, SHORT) if r["stop_" + short] == "iteration_limit"]
    selected = [{key: r[key] for key in (
        "error_model", "regularizer", "wrms_free", "wrms_conn", "wrms_disconn",
        "delta_wrms", "refined_delta_wrms", "refined_verdict", "gate1", "gate2", "verdict",
        "stop_free", "stop_conn", "stop_disconn", "steps_free", "steps_conn", "steps_disconn", *EXTRA)}
        for r in demo]
    full = [r["wrms_" + k] for r in demo for k in SHORT]
    h1 = [{k: r[k] for k in ("scenario", "base_miss", "fine_miss", "diff_miss_pp", "base_rank",
                              "fine_rank", "base_passes_both", "fine_passes_both", "conclusion_unchanged")}
          for r in mesh["rows"] if r["mode"] == "Joint"]
    ten = [r for r in demo if r["error_model"] == "10pct"]
    reversal = np.sign(ten[0]["delta_wrms"]) * np.sign(ten[1]["delta_wrms"]) == -1
    return dict(
        selected_fits=len(full), trajectory_count=len(multi), min_wrms=min(full), max_wrms=max(full),
        n_adequate=sum(int(r["adequate_" + k]) for r in demo for k in SHORT),
        n_data=demo[0]["n_data"], wrms_limit=demo[0]["wrms_limit"], selected=selected,
        all_abstain=all(r["verdict"].startswith("abstain_") for r in demo),
        all_gate1_failed=all(r["gate1"] == "fail" for r in demo),
        all_j_consistent=all(r["j_free_le_min_constrained"] for r in demo),
        j_consistency_tol=J_TOL, maximum_signed_j_gap=max(g["j_free_minus_min_constrained"] for g in groups),
        n_iteration_limit=len(limits), iteration_limit_fits=limits,
        any_iteration_limit_remaining=bool(limits),
        any_run_iteration_limit=any(r["stop_reason"] == "iteration_limit" for r in multi),
        total_runs_at_limit=sum(r["stop_reason"] == "iteration_limit" for r in multi),
        longest_trace=max(r["steps"] + 1 for r in multi),
        all_refined_verdicts_unchanged=all(r["verdict"] == r["refined_verdict"] for r in demo),
        all_start_audits_complete=all(g["sign_audit_complete"] for g in groups),
        l2_irls_sign_reversal_at_10pct=bool(reversal),
        l2_irls_sign_reversal_stable=bool(reversal and all(r["sign_stable_across_starts"] for r in ten)),
        h1_joint=h1, h1_scenario_order_unchanged=mesh["h1_scenario_order_unchanged"],
        h1_all_conclusions_unchanged=mesh["all_conclusions_unchanged"],
        h1_max_residual=mesh["max_residual"],
        h1_archive_max_abs_diff_sigma=mesh["archive_checks"]["max_abs_diff_sigma"],
        h1_joint_largest_scenario_shift_pp=max(abs(r["diff_miss_pp"]) for r in h1 if r["base_rank"]),
        units="Probabilities are fractions, *_pp are percentage-point differences; WRMS is dimensionless.")


def context_numbers():
    """Keep the catalogue bound, pair error, and three screening denominators separate."""
    obj = decode((DATA / "tipper_summary.json").read_bytes())
    core = obj["headline_core_any_sigma_T_002"]
    full, = [r for r in obj["fine_joint_comparisons"] if r["library"] == "complete" and
             r["target"] == "any" and r["sigma_T"] == .02 and r["sigma_s"] == 0.]
    require(full["joint"]["pair"] == full["joint_tipper"]["pair"] == ["M143", "M111"],
            "unexpected tipper pair")
    weak = [r for r in blind.read_csv(DATA / "robust_offgrid_models.csv") if
            (r["background"], r["rule"], r["role"]) == ("0", "screened", "weak_gap")]
    n, i, w = [sum(int(r[k]) for r in weak) for k in ("n", "issued", "wrong")]
    require((n, i, w) == (65536, 14691, 5185), "off-grid counts changed")
    return dict(core48_tm_pair_lower=core["TM only"]["pair_lower"],
                core48_joint_minimax=core["TE + TM (Joint)"]["minimax_lower"],
                catalogue147_joint_lower=full["joint"]["minimax_interval"][0],
                M143_M111_joint_error=full["joint"]["pair_lower"],
                M143_M111_joint_tipper_error=full["joint_tipper"]["pair_lower"],
                offgrid_reference_weak_seam=dict(total=n, issued=i, wrong_and_issued=w,
                    wrong_over_all=w/n, withheld_over_all=(n-i)/n, wrong_over_issued=w/i),
                forced_gap_delta_wrms_auc={r["comparison"]: float(r["auc"])
                    for r in blind.read_csv(DATA / "wave4_auc_unpaired.csv") if r["score"] == "delta_wrms"},
                synthetic_depth_km=[10, 15], field_anchor_depth_km=[3.4, 4.5],
                field_scope="Same-profile target; no independent connectivity truth.")


def make_tables(groups, demo, mesh, key):
    tables = {"table4_wave5.tex": field_table(demo), "tableS14_wave5.tex": field_table(demo, True),
              "tableS17_multistart.tex": table_s17(groups),
              "tableS18_3d_mesh_sensitivity.tex": table_s18(mesh["rows"])}
    for name, source in tables.items():
        require(source.count(r"\caption{") == source.count(r"\label{") == 1, f"{name}: caption/label")
        require(source.count("{") == source.count("}") and source.count("$") % 2 == 0,
                f"{name}: unbalanced TeX")
        for env in ("table", "tabular", "tabular*"):
            require(source.count(r"\begin{" + env + "}") == source.count(r"\end{" + env + "}"),
                    f"{name}: unbalanced {env}")
    return {**{k: v.encode("utf-8") for k, v in tables.items()}, "wave5_key_numbers.json": encode(key)}


def hashes(mapping):
    return {k: digest(v) for k, v in mapping.items()}


def merge_products(groups, demo, multi, models, mesh, z, provenance, header, old, replays, context):
    data = {DEMO: csv_bytes(demo, header + EXTRA), MODELS: pack(models), MULTI: csv_bytes(multi, RUN_COLS)}
    key = headlines(groups, demo, multi, mesh)
    key["wave4_context"] = context
    checks = dict(
        locked_masks={k: {"cells": int(models[k].sum()), "sha256": digest(models[k].tobytes())} for k in MASKS},
        all_j_consistent=key["all_j_consistent"], n_iteration_limit=key["n_iteration_limit"],
        l2_irls_sign_reversal_stable=key["l2_irls_sign_reversal_stable"],
        max_abs_wrms_error=max(r["replay_abs_wrms_error"] for g in groups for r in g["runs"]),
        n_replayed=len(replays), max_selected_replay_error=max(r["abs_wrms_replay_error"] for r in replays),
        n_complete_traces=len(multi), longest_trace=key["longest_trace"], trace_capacity=CAPACITY)
    summary = dict(
        study="Wave 5 Umatilla multi-start re-inversion with frozen Wave 4 masks",
        config=CONFIG, groups=groups, checks=checks, selected_forward_replays=replays,
        provenance={**provenance, "output_sha256": hashes(data),
                    "observation_source": {k: old["provenance"][k] for k in
                        ("doi", "citation", "archive", "archive_sha256", "n_edi")
                        if k in old.get("provenance", {})}},
        target=dict(**old["target"], selection_source="Frozen Wave 4; anchor resistivities refer to that fit."),
        observation_model=old["observation_model"], decision_rule=old["decision_rule"],
        definitions=dict(
            objective="J = chi2 / weight_scale + lambda * regularizer, compared within a group only",
            j_test="J_free - min(J_C, J_D) <= 1e-6; necessary consistency, not global optimality",
            free_objective_above_constrained="legacy Wave 4 column uses signed gap > 1e-7",
            multistart="Rows follow group and run order. delta_wrms and verdict refer to the matched "
                       "free/C/D triple in multistart_comparison_index. Scope selected_group_only marks "
                       "an unpaired run reporting the selected group context, not an individual decision.",
            selection="Use selected_run_index[error, regularizer, case] on the multistart_* axis, "
                      "or (source_shard, error_idx, reg_idx, run_id); IDs need not be globally unique.",
            sign="All original starts tested and all D-C signs equal to the nonzero selected sign.",
            trace="Rows 0..steps inclusive; unused rows are zero-filled. Never infer length from zeros.",
            refinement="refined_predicted uses the same axes as predicted. Fixed-model replay at double "
                       "forward resolution; no new inversion.",
            stops={"P": "stationary", "S": "stable_objective_and_wrms", "L": "iteration_limit"}))
    data[SUMMARY] = encode(summary)
    fine = {FINE + ".csv": csv_bytes(mesh["rows"]), FINE + ".npz": pack(z)}
    data.update(fine)
    data[FINE + ".json"] = encode({**mesh, "provenance": {**provenance, "output_sha256": hashes(fine)}})
    tables = make_tables(groups, demo, mesh, key)
    return data, tables, key


def provenance(packets, shard_hashes, baseline):
    sources = [DATA / n for n in ("umatilla_profile_demo.csv", "umatilla_profile_models.npz",
               "umatilla_profile_summary.json", "wave4_3d_blind.csv", "wave4_3d_summary.json",
               "strike_fine_stations.csv", "strike_fine_primary.csv", "strike_fine_solves.csv",
               "te_anchor.npz", "tm_fine.npz",
               "tipper_summary.json", "robust_offgrid_models.csv", "wave4_auc_unpaired.csv", "all_pairs.csv")]
    sources += [REPO / n for n in ("field_profile_demo.py", "wave4_3d_blind.py", "plot_fig12.py",
                                  "strike_sweep.py", "strike_forward.py", "forward_te.py",
                                  "forward_tm.py", "design.py", "fv3d.py", "fv3d_run.py",
                                  "field.py", "smooth_operators.py", "inversion_ensemble.py", "robust.py",
                                  "data/source/edis.zip")]
    sources += [HERE / n for n in ("merge_wave5.py", "verify_wave5.py", "plot_fig12_wave5.py")]
    sources += [HERE / ("run_" + s + ".py") for s in STEMS if (HERE / ("run_" + s + ".py")).is_file()]
    return dict(baseline=baseline, shard_sha256=shard_hashes,
                source_sha256={p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in sources},
                environment=dict(python=platform.python_version(), platform=platform.platform(),
                                 numpy=np.__version__, scipy=scipy.__version__, workers=3, math_threads=1),
                commands=dict(build="python -B wave5/merge_wave5.py",
                              verify="python -B wave5/verify_wave5.py"),
                shards={k: {field: v for field, v in doc.items()
                            if field not in ("groups", "solves", "offset_checks")}
                        for k, (doc, _) in packets.items()})


def build():
    import verify_wave5 as verify
    packets, inputs = load_shards(SHARDS)
    baseline = verify.check_baseline()
    prov = provenance(packets, inputs, baseline)
    locked = unpack((DATA / "umatilla_profile_models.npz").read_bytes())
    header = next(csv.reader(io.StringIO((DATA / "umatilla_profile_demo.csv").read_text(encoding="utf-8-sig"))))
    old = decode((DATA / "umatilla_profile_summary.json").read_bytes())
    groups, demo, multi, models = merge_uma(packets, locked)
    print(f"Umatilla: {len(multi)} full trajectories, 18 selected fits; masks locked.", flush=True)
    blind.check_design()
    z, mesh = join_fine(packets, blind.sweep.load("fine"))
    evaluate_fine(z, mesh, read_base(), *blind.independent_templates())
    print("3-D: 60 solves, 13 comparisons. Replaying 18 models on both forward grids...", flush=True)
    replays = replay_selected(models, demo)
    data, tables, key = merge_products(groups, demo, multi, models, mesh, z, prov, header, old, replays,
                                       context_numbers())
    data_dir = MemoryDir(data)
    result = verify.verify_data(data_dir, DATA, MemoryDir(tables))
    import plot_fig12_wave5 as plot
    pdf, preview = io.BytesIO(), io.BytesIO()
    figure = plot.render(data_dir, DATA, pdf, preview)
    require(figure["fine_points"] == 12 and pdf.getvalue().startswith(b"%PDF-") and
            preview.getvalue().startswith(b"\x89PNG\r\n\x1a\n"), "incomplete Fig. 12 render")
    key["figure12"] = figure
    tables["wave5_key_numbers.json"] = encode(key)
    verify.check_figure(MemoryDir(tables), pdf.getvalue(), preview.getvalue())
    require(verify.check_baseline() == baseline, "Wave 4 baseline changed during merge")
    require(all(digest((SHARDS / n).read_bytes()) == h for n, h in inputs.items()),
            "a shard changed mid-merge; rerun after producers finish")
    require(all(digest((ROOT / n).read_bytes()) == h for n, h in prov["source_sha256"].items()),
            "a dependency changed during merge; retry")
    files = {**{DATA / k: v for k, v in data.items()}, **{TABLES / k: v for k, v in tables.items()},
             REPO / "figures" / "fig12.pdf": pdf.getvalue(), PREVIEW_PATH: preview.getvalue()}
    return files, result


def replace_file(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".wave5-", dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if temp:
            temp.unlink(missing_ok=True)


def publish(files):
    """Verify before publish; restore prior bytes if a write or final readback fails."""
    previous, changed = {}, []
    for path, raw in files.items():
        require(path.resolve() == path and not path.is_symlink(), f"unsafe destination: {path}")
        require(raw, f"empty product: {path}")
        previous[path] = path.read_bytes() if path.exists() else None
    try:
        for path, raw in files.items():
            if previous[path] != raw:
                replace_file(path, raw)
                changed.append(path)
        for path, raw in files.items():
            require(path.read_bytes() == raw, f"readback mismatch: {path}")
    except BaseException:
        for path in reversed(changed):
            if previous[path] is None:
                path.unlink(missing_ok=True)
            else:
                replace_file(path, previous[path])
        raise
    return len(changed)


# The fixture below is entirely synthetic. It calls the same readers, gates, risk
# integrals, serialisers and independent verifier as the real build. No output paths
# or Wave 4 input paths are opened, and it never calls publish().
def dummy_field(files):
    shape = (2, 20, 8, 2)
    mask = (np.arange(160) < 150).reshape(20, 8)
    a = dict(error_models=np.array(fpd.ERRORS), regularizers=np.array(fpd.PENALTIES),
             hypotheses=np.array(fpd.CASES), trace_columns=np.array(fpd.TRACE),
             x_edges_km=np.arange(27.), z_edges_km=np.arange(16.), mask=mask, floors=fpd.FLOORS,
             sigma=np.ones((3,) + shape), observation=np.zeros(shape), initial_predicted=np.full(shape, 9.),
             predicted=np.full((3, 2, 3) + shape, 9.), steps=np.zeros((3, 2, 3), int),
             stop_reason=np.full((3, 2, 3), "stationary"), trace=np.zeros((3, 2, 3, 1, 9)))
    a.update({k: np.zeros((15, 26), bool) for k in MASKS})
    a["roi"][9:12, 4:17] = True
    a["anchors"][10, [4, 16]] = True
    a["link"][10, 4:17] = True
    a["barrier"][9:12, 8] = True
    a["trace"][..., 1:3] = (9., 50000.)
    D = fpd.difference_matrix(a["x_edges_km"], a["z_edges_km"])
    baseline = {k + "_" + s: x for s in SHORT for k, x in (
        ("wrms", 9.), ("j", 50000.), ("steps", 0), ("stop", "stationary"), ("pg", 0.))}
    baseline["delta_wrms"] = 0.
    for tag, pairs in UMA.items():
        groups, arrays = [], {}
        for e, p in pairs:
            runs = []
            def add(rid, phase, init, case, w, stop="stationary"):
                prefix = f"p{p}_{rid}"
                m = np.full((15, 26), np.log(100.))
                if case:
                    m[a["link" if case == 1 else "anchors"]] = np.log(10.)
                y = np.full(shape, float(w))
                j = 600*w**2/fpd.weight_scale(a, e) + 4*fpd.regularizer(D @ (m.ravel()-np.log(100.)), p)
                n = 240 if stop == "iteration_limit" else 3
                pg = 0. if stop == "stationary" else .1
                t = np.zeros((n+1, 9))
                t[:, 0], t[:, 1] = np.arange(n+1), np.linspace(9., w, n+1)
                t[:, 2], t[:, 3] = np.linspace(50000., j, n+1), .1
                if stop == "stable_objective_and_wrms":
                    t[1:3, 1:3] = np.array([[w, j]]) * np.array([[1.000002], [1.000001]])
                t[-1, 3] = pg
                for k, v in (("trace", t), ("log_rho", m), ("predicted", y)):
                    arrays[prefix + "__" + k] = v
                runs.append(dict(run_id=rid, phase=phase, init_label=init, constraint=fpd.CASES[case],
                                 steps=n, stop_reason=stop, final_wrms=w, final_pg=pg, final_j=j,
                                 final_chi2=600*w*w, wrms_te=w, wrms_tm=w, replay_abs_wrms_error=0.,
                                 bottleneck_ohm_m=10. if case == 1 else 100., runtime_s=1., npz_key=prefix))
                return runs[-1]

            closure = (e, p) == (1, 1)
            for i, start in enumerate(STARTS):
                limit = (e, p, i) == (0, 0, 0)
                add(f"free{i}", "multistart_free", start, 0, 6. if closure else 2.,
                    "iteration_limit" if limit else "stationary")
            initial = runs[0]
            cw, dw = (4., 3.) if (e, p) == (2, 0) else (3., 4.)
            if closure:
                add("oldC", "final_constrained", "best_free", 1, cw)
                add("oldD", "final_constrained", "best_free", 2, dw)
            f = add("release", "closure_free", "closure_from_conn", 0, 2.) if closure else initial
            c = add("C", "final_constrained", "best_free", 1, cw, "stable_objective_and_wrms")
            d = add("D", "final_constrained", "best_free", 2, dw)
            gate = fpd.gate_metrics([arrays[r["npz_key"]+"__predicted"] for r in (f, c, d)], a, e)
            audit = [dict(init_label=k, free_j=initial["final_j"], free_wrms=initial["final_wrms"],
                          conn_j=c["final_j"], conn_wrms=cw, disconn_j=d["final_j"],
                          disconn_wrms=dw, delta_wrms=dw-cw) for k in STARTS]
            if (e, p) == (0, 1):
                # A distinct paired check reverses the selected sign. This must
                # appear both in the ledger and in the group's stability flag.
                alt_c = add("alt_C", "start_constrained_check", STARTS[1], 1, 4.)
                alt_d = add("alt_D", "start_constrained_check", STARTS[1], 2, 3.)
                audit[1].update(conn_j=alt_c["final_j"], conn_wrms=4., disconn_j=alt_d["final_j"],
                                disconn_wrms=3., delta_wrms=-1.)
            groups.append(dict(error_model=fpd.ERRORS[e], regularizer=fpd.PENALTIES[p],
                               error_idx=e, reg_idx=p, runs=runs, wave4_baseline=baseline,
                               selected_best_free_run_id=f["run_id"], selected_conn_run_id="C",
                               selected_disconn_run_id="D", closure_rounds=int(closure),
                               j_free_le_min_constrained=True,
                               j_free_minus_min_constrained=f["final_j"] - min(c["final_j"], d["final_j"]),
                               per_start_sign_audit=audit, gate_metrics=gate, notes="Synthetic only",
                               refined_check={"refined_" + k: gate[k] for k in REFINED}))
        files["uma_" + tag + ".json"] = encode(dict(shard=tag, command="fixture", config=CONFIG,
            environment=dict(python="test", numpy="test", scipy="test"), groups=groups))
        files["uma_" + tag + ".npz"] = pack(arrays)
    return a


def dummy_fine(files, old):
    # Mirrored, distinct observations; a nonzero perturbation on the offset line
    # detects an implementation that inadvertently uses the centre for S3.
    ref = {(i, mode): np.ones((5, 12, 2)) * blind.fv.SIG * (.12 * j)
           for j, i in enumerate(blind.IDS) for mode in CHANNELS}
    archive = {(mode, 20.): np.stack([ref[i, mode] for i in (0, 13)]) for mode in CHANNELS}
    primary, stations = [], []
    for mode in CHANNELS:
        for j, t in enumerate(blind.BAND):
            primary.append(dict(mode=mode, period_s=t, strike_km=20., lnrho_primary=0.,
                                lnrho_exact=0., phase_primary=0., phase_exact=0.))
            for x in blind.stations:
                b = ref[13, mode][j, 0]
                stations.append(dict(mode=mode, period_s=t, x_km=x, strike_km=20., lnrho_open=0.,
                                     phase_open_deg=0., lnrho_floor=b[0], phase_floor_deg=b[1]))
    old["strike_fine_primary.csv"] = csv_bytes(primary)
    old["strike_fine_stations.csv"] = csv_bytes(stations)
    old["strike_fine_solves.csv"] = csv_bytes([
        dict(mode=m, period_s=t, strike_km=20., model=f"M{i:03d}", nx=1, ny=1, nz=1, unknowns=1)
        for m in CHANNELS for t in blind.BAND for i in (0, 13)])
    for part, indices in PARTS.items():
        a = dict(period_indices=np.array(indices), model_ids=np.array(blind.IDS),
                 offset_model_ids=np.array([0, 13]))
        solves, offsets = [], []
        for mode in CHANNELS:
            subset = [i-12 for i in indices]
            a["centre_" + mode] = np.stack([ref[i, mode][subset] for i in blind.IDS], axis=1)
            a["offset_" + mode] = a["centre_" + mode][:, [0, 2]] + .02*blind.fv.SIG
        for p in indices:
            for i in blind.IDS:
                common = dict(period_idx=p, period_s=blind.periods[p], model_idx=i, model_id=f"M{i:03d}")
                for m in CHANNELS:
                    solves.append(dict(**common, mode=m, nx=1, ny=1, nz=1, unknowns=1, iterations=1,
                                       primary_bias_max_sigma=0., centre_check_rel_err=0.,
                                       residual=1.e-9, seconds=1.))
                if i in (0, 13):
                    offsets.append(dict(**common, tensor_cond=1., single_source_diff_sigma=0.))
        files["fine3d_" + part + ".json"] = encode(dict(
            shard=part, command="fixture", environment=dict(python="test", numpy="test", scipy="test"),
            grid=GRID, aspect=1., length_km=20., period_indices=indices, periods_s=blind.periods[list(indices)],
            model_ids=blind.IDS, solves=solves, offset_checks=offsets,
            archive_checks=dict(compared_scalars=96*len(indices), max_abs_diff_sigma=0.)))
        files["fine3d_" + part + ".npz"] = pack(a)
    rows = [blind.evaluate(s, m, 1., ref, ref, "3D") for s in blind.SCENARIOS for m in blind.MODES]
    control = blind.evaluate(CONTROL, "Joint", 1., ref, ref, "3D")
    old["wave4_3d_blind.csv"] = csv_bytes(rows)
    old["wave4_3d_summary.json"] = encode(dict(finite_strike=dict(
        periods_s=blind.BAND, stations_km=blind.stations, central_pair_joint_control=[control])))
    return ref, archive, {(r["scenario"], r["mode"]): r for r in rows + [control]}


def selftest():
    import verify_wave5 as verify
    files, old = {}, {}
    a = dummy_field(files)
    old["umatilla_profile_models.npz"] = pack(a)
    ref, archive, base = dummy_fine(files, old)
    packets, _ = load_shards(MemoryDir(files))
    groups, demo, multi, models = merge_uma(packets, a)
    models["refined_predicted"] = models["predicted"].copy()
    z, mesh = join_fine(packets, archive)
    evaluate_fine(z, mesh, base, ref, 0.)
    header = list(demo[0])[:-len(EXTRA)]
    old["umatilla_profile_demo.csv"] = csv_bytes([{k: row[k] for k in header} for row in demo])
    fixture = dict(target={}, decision_rule={}, observation_model={})
    checks = [dict(error_model=g["error_model"], regularizer=g["regularizer"],
                   constraint=case, abs_wrms_replay_error=0.) for g in groups for case in fpd.CASES]
    context = dict(core48_tm_pair_lower=.2831, core48_joint_minimax=.0457,
        catalogue147_joint_lower=.4739, M143_M111_joint_error=.4690, M143_M111_joint_tipper_error=.4688,
        offgrid_reference_weak_seam=dict(total=65536, issued=14691, wrong_and_issued=5185,
            wrong_over_all=5185/65536, withheld_over_all=50845/65536, wrong_over_issued=5185/14691),
        forced_gap_delta_wrms_auc=dict(full=211/400, cross_seed=192/380),
        synthetic_depth_km=[10, 15], field_anchor_depth_km=[3.4, 4.5])
    data, tables, key = merge_products(groups, demo, multi, models, mesh, z, {"synthetic": True},
        header, fixture, checks, context)
    require(len(data) == 7 and len(tables) == 5 and key["longest_trace"] == 241 and
            key["l2_irls_sign_reversal_stable"] and key["all_j_consistent"] and key["all_abstain"] and
            key["n_iteration_limit"] == 1 and demo[3]["closure_rounds"] == 1, "fixture headline flags")
    require(not demo[1]["sign_stable_across_starts"] and demo[1]["delta_wrms"] > 0 and
            any(r["phase"] == "start_constrained_check" and r["delta_wrms"] < 0 for r in multi),
            "paired sign reversal was lost")
    require(all(np.array_equal(a[k], models[k]) for k in MASKS), "fixture masks changed")
    require((pack(unpack(data[MODELS])) == data[MODELS]) and tables == make_tables(groups, demo, mesh, key),
            "non-deterministic outputs")
    result = verify.verify_data(MemoryDir(data), MemoryDir(old), MemoryDir(tables))
    # Exercise Gate 2 rather than hard-coding the archived all-abstain outcome.
    for scores, expected in (((.5, .7, .8), "abstain_both_paths_adequate"),
                             ((.5, .7, 2.), "conditional_connected_only"),
                             ((.5, 2., .7), "conditional_disconnected_only"),
                             ((2., .7, 2.), "abstain_absolute_misfit")):
        pred = [np.full_like(a["observation"], score) for score in scores]
        answer = fpd.gate_metrics(pred, a, 0)
        other = verify.gate(np.stack([fpd.residual(y, a, 0) for y in pred]))
        require(answer["verdict"] == other["verdict"] == expected, "gate branching mismatch")
    bad = 0
    def rejects(action):
        nonlocal bad
        try:
            action()
        except (ValueError, AssertionError, KeyError, RuntimeError):
            bad += 1
        else:
            raise AssertionError("negative control was not rejected")

    denominators = (r"Of 65\,536 observations, 14\,691 received labels and 5\,185 were wrong. "
                    r"Of all draws 7.91\% were wrong and 77.58\% were withheld. "
                    r"Among issued labels 35.29\% were wrong.")
    paper = (r"\section{Results} For 48 synthetic sections the TM bound is 28.31\% and the joint "
             r"error about 4.57\%. For 147 models the lower bound is 47.39\%. For M143 and M111 "
             r"only, 46.90\% becomes 46.88\% with tipper. The forced gap-locking AUC is 0.5275, "
             r"or 0.5053 excluding same-seed comparisons. Unlike the 10--15~km synthetic target, "
             r"the Umatilla 3.4--4.5~km target was selected on the same profile. There is no known "
             r"connectivity truth. An electrical link does not prove fluid transport. "
             r"See Tables~S17 and S18. \fig{.99}{fig12}{Results}{Test} " + denominators)
    supplement = denominators + r"\input{tableS17_multistart.tex}\input{tableS18_3d_mesh_sensitivity.tex}"

    def prose(text, bullets="- Example bullet\n"*5):
        tmp = MemoryDir({"manuscript.tex": text.encode(), "validation.tex": supplement.encode(),
                         "Highlights.txt": bullets.encode()})
        verify.check_documents(tmp, MemoryDir(tables), tmp / "Highlights.txt")

    prose(paper)
    rejects(lambda: prose(paper.replace("47.39", "46.90")))
    rejects(lambda: prose(paper.replace("35.29", "7.91")))
    rejects(lambda: prose(paper + " Umatilla provides ground-truth validation."))
    rejects(lambda: prose(paper.replace("forced gap-locking", "all-inversion")))
    rejects(lambda: prose(paper.replace("does not prove", "proves")))
    rejects(lambda: prose(paper.replace("{fig12}", "{fig_field_and_3d_blind}")))
    rejects(lambda: prose(paper, ("- " + "x"*84 + "\n")*5))
    doc, arrays = packets["uma_reported"]
    t = arrays["p0_free0__trace"]
    arrays["p0_free0__trace"] = t[:61]
    rejects(lambda: merge_uma(packets, a))
    arrays["p0_free0__trace"] = t
    doc["groups"][0]["j_free_le_min_constrained"] = False
    rejects(lambda: merge_uma(packets, a))
    doc["groups"][0]["j_free_le_min_constrained"] = True
    doc["groups"][0]["runs"][0]["replay_abs_wrms_error"] = 1.e-12
    rejects(lambda: merge_uma(packets, a))
    part, v = packets["fine3d_part2"]
    v["period_indices"][0] = 14
    rejects(lambda: join_fine(packets, archive))
    v["period_indices"][0] = 15
    v["centre_TE"][:, 0] += 1.e-4
    rejects(lambda: join_fine(packets, archive))
    rejects(lambda: unpack(pack({"x": np.array([np.nan])})))
    rejects(lambda: decode(b'{"test":1e999}'))
    rejects(lambda: load_shards(MemoryDir({})))
    print("SELFTEST PASS (synthetic only, RAM): 6 shards, 7 data files, 4 TeX tables + key numbers.")
    print(f"{result['field']['trajectories']} trajectories, 18 selections, 241-row trace, "
          f"13 mesh comparisons, {bad} rejected corruptions. No project data read or written.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--selftest", action="store_true", help="synthetic schema and integration tests, RAM only")
    mode.add_argument("--dry-run", action="store_true", help="verify and render real inputs without publishing")
    args = parser.parse_args()
    require(__debug__, "the archived reference routines require assertions; do not use -O")
    if args.selftest:
        selftest()
        return
    files, result = build()
    print("Verified:", json.dumps(result, default=fpd.as_json, sort_keys=True))
    print("Fig. 12 SHA-256:", digest(files[REPO / "figures" / "fig12.pdf"]))
    if args.dry_run:
        print(f"DRY RUN: verified {len(files)} products in memory; no publications written.")
    else:
        count = publish(files)
        print(f"Published and reopened {len(files)} products ({count} changed).")
        print(f"Data: {DATA}\nTables: {TABLES}\nFigure: {REPO / 'figures' / 'fig12.pdf'}")
        print("Manuscript integration: change the figure basename to fig12 and its references to fig:fig12.")
        print("After integrating the tables and text, run python -B wave5/verify_wave5.py")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, AssertionError, OSError, RuntimeError, TypeError) as exc:
        sys.exit(f"Wave 5 merge failed: {type(exc).__name__}: {exc}")
