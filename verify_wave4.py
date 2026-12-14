"""Read-only checks for the observed profile and blind-transfer results.

No Earth model is solved or refitted. Inputs are the delivered arrays, tables
and metadata only. Use python -B verify_wave4.py with assertions enabled.
"""
import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["SOURCE_DATE_EPOCH"] = "0"
sys.dont_write_bytecode = True

import numpy as np
from scipy.special import ndtr, ndtri, roots_legendre
from scipy.stats import chi2, ncx2

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_json(p):
    return json.loads(p.read_bytes())


def table(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, strict=True))


def near(x, y, atol=1.e-10):
    np.testing.assert_allclose(np.asarray(x, float), np.asarray(y, float),
                               rtol=0, atol=atol, equal_nan=False)


def check_inputs(profile, transfer):
    prov = profile["provenance"]
    assert digest(ROOT / prov["archive"]) == prov["archive_sha256"]
    for name, expected in {**prov["raw_table_sha256"], **prov["output_sha256"],
                           **transfer["provenance"]["table_sha256"]}.items():
        assert digest(DATA / name) == expected, name
    assert digest(ROOT / "wave4_3d_blind.py") == transfer["provenance"]["script_sha256"]
    pilots = read_json(ROOT / "pilot" / "pilot_reconciliation_report.json")["pilots"]
    for name, expected in prov["code_sha256"].items():
        actual = digest(ROOT / name)
        if name in pilots:
            assert expected == pilots[name]["generating_sha256"]
            assert actual in {expected, pilots[name]["distributed_sha256"]}, name
        else:
            assert actual == expected, name


def observations(z):
    # Rotate geographic transfer functions, independently propagate errors,
    # reconstruct the paired observation mask and count scalar observations.
    a = np.deg2rad(float(z["profile_azimuth_deg"]) - 90.)
    c, s = np.cos(a), np.sin(a)
    rot = np.array([[c, s], [-s, c]])
    geo = z["z_geo"]
    imp = rot @ geo @ rot.T
    var = (rot**2) @ z["var_geo"] @ (rot.T**2)
    near(imp.real, z["z_rotated"].real)
    near(imp.imag, z["z_rotated"].imag)
    near(var, z["var_rotated"])
    modes = np.array([imp[..., 0, 1], -imp[..., 1, 0]])
    e = np.sqrt(np.array([var[..., 0, 1], var[..., 1, 0]])) / abs(modes)
    mask = np.all((0 < e) & (e <= .20), axis=0)
    assert mask.sum() == 150 and np.array_equal(mask, z["mask"])
    assert mask.sum(axis=1).tolist() == [8] * 17 + [6, 5, 3]
    obs = np.stack([np.log(.2 * z["periods_s"][None, :, None] * abs(modes)**2),
                    np.angle(modes, deg=True)], axis=-1)
    near(obs, z["observation"])
    near(z["floors"], [[0, 0], [.05, 1.43], [.10, 2.86]])
    sigma = np.maximum(e[None, ..., None] * [2., 180 / np.pi],
                       z["floors"][:, None, None, None, :])
    near(sigma, z["sigma"])
    pt = np.linalg.solve(geo.real, geo.imag)
    beta = .5 * np.rad2deg(np.arctan2(pt[..., 0, 1] - pt[..., 1, 0],
                                       pt[..., 0, 0] + pt[..., 1, 1]))
    near(beta, z["beta_deg"])
    assert round(float(np.median(abs(beta[mask]))), 2) == 4.08
    assert round(float(np.ptp(z["stations_km"])), 2) == 8.13
    return obs, sigma, mask


def field(meta):
    records = table("umatilla_profile_demo.csv")
    by_setting = {(r["error_model"], r["regularizer"]): r for r in records}
    assert len(by_setting) == len(records) == 6
    with np.load(DATA / "umatilla_profile_models.npz", allow_pickle=False) as z:
        obs, sigma, mask = observations(z)
        assert list(z["hypotheses"]) == ["free", "connected", "disconnected"]
        assert list(z["error_models"]) == ["reported", "5pct", "10pct"]
        assert list(z["regularizers"]) == ["L2", "L1_IRLS"]
        rho = z["rho_ohm_m"]
        near(np.exp(z["log_rho"]), rho)
        assert rho.shape == (3, 2, 3, 15, 26)
        assert z["link"].sum() == 13 and z["barrier"].sum() == 3
        assert np.all(z["roi"][z["link"] | z["barrier"]])
        near(z["z_edges_km"][np.unique(np.where(z["link"])[0])[0]:][:2], [3.4, 4.5])
        assert np.max(rho[:, :, 1][:, :, z["link"]]) <= 10 + 1.e-7
        assert np.max(rho[:, :, 2][:, :, z["anchors"]]) <= 10 + 1.e-7
        assert np.min(rho[:, :, 2][:, :, z["barrier"]]) >= 100 - 1.e-7
        nd = int(4 * mask.sum())
        q = ncx2.ppf(.999, nd, .10**2)
        limit = math.sqrt(q / nd)
        near(limit, 1.089941162316008)
        largest, passed, signs = 0., 0, []
        for (i, err), (j, pen) in ((x, y) for x in enumerate(z["error_models"])
                                   for y in enumerate(z["regularizers"])):
            r = by_setting[err, pen]
            assert int(r["n_data"]) == nd == 600
            near(r["wrms_limit"], limit)
            near(r["chi2_limit"], q)
            pred = z["predicted"][i, j]
            res = ((pred - obs) / sigma[i])[:, :, mask, :]
            ss = np.sum(res.reshape(3, nd)**2, axis=1)
            rms = np.sqrt(ss / nd)
            gate1 = ss[0] <= q and min(ss[1:]) <= q
            assert not gate1 and not np.any(ss <= q)
            assert (r["gate1"], r["gate2"], r["verdict"]) == (
                "fail", "not_reached", "abstain_absolute_misfit")
            d = np.linalg.norm(res[2] - res[1])
            near(r["path_distance_sigma"], d)
            near(r["analytic_lr_threshold"], max(0., d * (ndtri(.95) + .1 - d/2)))
            near(r["delta_wrms"], rms[2] - rms[1])
            near(r["delta_chi2"], ss[2] - ss[1], 5.e-8)
            for h, tag in enumerate(("free", "conn", "disconn")):
                largest = max(largest, abs(float(r["wrms_" + tag]) - rms[h]))
                near(r["chi2_" + tag], ss[h], 5.e-8)
                assert r["adequate_" + tag] == "False"
                assert float(r["refined_wrms_" + tag]) > limit
                n = int(z["steps"][i, j, h])
                trace = z["trace"][i, j, h, :n+1]
                near(trace[-1, 1], rms[h])
                assert np.min(trace[:, 1]) > limit and np.all(np.diff(trace[:, 2]) < 0)
                passed += 1
            assert r["refined_verdict"] == r["verdict"]
            near(r["refined_delta_wrms"], float(r["refined_wrms_disconn"]) -
                 float(r["refined_wrms_conn"]))
            assert np.sign(rms[2] - rms[1]) == np.sign(float(r["refined_delta_wrms"]))
            if err == "10pct":
                signs.append(f"{rms[2]-rms[1]:+.6f}")
        assert passed == 18 and largest < 1.e-11
        assert signs == ["-0.005239", "+0.003151"]
        checks = meta["checks"]
        assert checks["n_replayed"] == 18 and checks["max_abs_wrms_error"] < 1.5e-14
        assert checks["refined_verdict_agreement_count"] == 6
        print(f"PASS Umatilla: 600 scalars; 18/18 above {limit:.6f}; ABSTAIN; "
              f"10% D-C {signs[0]} / {signs[1]}; archived refined decisions agree (6/6)")


def blind(info):
    assert info["finite_solves"] == 240 and info["invariant_solves"] == 60
    assert info["max_residual"] < 1.15e-8
    assert sum(v["solves"] for v in info["checks_by_aspect"].values()) == 300
    data = table("wave4_3d_blind.csv")
    idx = {(r["scenario"], float(r["aspect"]), r["mode"]): r for r in data}
    cases = sorted(info["hypotheses"])
    assert len(data) == len(idx) == 60
    assert set(idx) == {(k, a, m) for k in cases for a in (.6, 1., 2., 4., np.inf)
                        for m in ("TE", "TM", "Joint")}
    # Independent probability integral using SciPy's noncentral chi-square CDF.
    # Test absolute errors here, not relative precision below machine range.
    nodes, weights = roots_legendre(144)
    for (k, a, mode), r in idx.items():
        design = info["hypotheses"][k]
        assert (r["open_id"], r["bridge_id"]) == (design["open"]["id"], design["bridge"]["id"])
        assert r["templates"] == "2D"
        if np.isfinite(a):
            assert (r["truth_source"], r["grid"]) == ("3D", "base")
            near(r["y_over_H"], design["y_over_H"])
            near(r["full_km"], 20 * a)
        else:
            assert r["truth_source"] == "2D"
        n = int(r["n"])
        assert n == (240 if mode == "Joint" else 120)
        d = float(r["template_d"])
        q = chi2.ppf(.95, n)
        lo, hi = max(0., d/2 - np.sqrt(q)), d/2 + np.sqrt(q)
        x = lo + (hi-lo)*(nodes+1)/2
        near(r["matched_error"], ndtr(-float(r["matched_d"])/2))
        err, issued, wrong, held = [], [], [], []
        for j, label in enumerate(("open", "bridge")):
            b = float(r[label + "_projected_mean"])
            nc = float(r[label + "_orthogonal_nc"])
            miss = ndtr((1-2*j)*b)
            near(r["miss" if j else "false_bridge"], miss)
            err.append(miss)
            cdf = ncx2.cdf(q-(x-d/2)**2, n-1, nc)
            mass = [np.dot(weights*cdf, np.exp(-.5*(x-sign*b)**2)) *
                    (hi-lo)/(2*np.sqrt(2*np.pi)) for sign in (-1, 1)]
            issued.append(sum(mass))
            wrong.append(mass[1-j])
            held.append(1 - sum(mass))
            near(r[label + "_abstain95"], held[-1], 3.e-8)
            near(r[label + "_wrong_and_issued"], wrong[-1], 3.e-8)
        near(r["forced_error"], np.mean(err))
        near(r["issued"], np.mean(issued), 3.e-8)
        near(r["abstain95"], np.mean(held), 3.e-8)
        near(r["wrong_and_issued"], np.mean(wrong), 3.e-8)
        near(r["error_if_issued"], 10**(float(r["log10_wrong_and_issued"]) -
                                      float(r["log10_issued"])), 1.e-9)
        assert int(r["passes_both"]) == int(max(err) <= .05 and max(held) <= .1)
    misses = [f"{float(idx[k, 1., 'Joint']['miss']):.2%}" for k in cases]
    assert misses == ["13.51%", "58.78%", "89.94%", "99.98%"]
    refs = {(r["grid"], float(r["aspect"])): r for r in table("strike_summary.csv")
            if r["templates"] == "2D" and r["mode"] == "Joint"}
    assert f"{float(refs['fine', 1.]['bridge_error']):.2%}" == "54.85%"
    for r in info["central_pair_joint_control"]:
        # 0.6 is new; only 1, 2 and 4 also occur in the reference sweep.
        if float(r["aspect"]) == .6:
            continue
        ref = refs["base", float(r["aspect"])]
        near(r["abstain95"], ref["abstain"], 3.e-8)
        near(r["miss"], ref["bridge_error"])
    assert f"{float(refs['base', 4.]['abstain']):.2%}" == "6.57%"
    assert f"{float(idx[cases[2], 4., 'Joint']['abstain95']):.2%}" == "30.32%"
    assert f"{float(idx[cases[3], 4., 'Joint']['error_if_issued']):.2%}" == "18.43%"
    print("PASS blind transfer: 60 rows including 12 self-controls; joint misses " +
          ", ".join(misses) + "; fine reference 54.85%")


def gap_auc():
    scores = table("inversion_ensemble_20seeds.csv")
    idx = {(r["truth"], int(r["noise_seed"])): r for r in scores}
    assert len(scores) == len(idx) == 40
    results = table("wave4_auc_unpaired.csv")
    assert len(results) == 4
    for score in ("wrms", "chi2"):
        x = np.zeros((2, 20))
        for j, truth in enumerate(("bridge", "open")):
            for i in range(20):
                r = idx[truth, 18+i]
                x[j, i] = float(r["locked_"+score]) - float(r["l2_"+score])
                near(x[j, i], r["delta_"+score])
        assert np.unique(x).size == 40
        h = x[0, :, None] > x[1, None, :]
        ranks = np.argsort(np.argsort(x.ravel())).reshape(2, 20)
        assert int(h.sum()) == 211 and np.trace(h) == 19
        for label, keep in (("full", np.ones_like(h)), ("cross_seed", ~np.eye(20, dtype=bool))):
            row, = [r for r in results if r["score"] == "delta_"+score and r["comparison"] == label]
            wins = int(h[keep].sum())
            assert (wins, keep.sum()) == (int(row["wins"]), int(row["pairs"]))
            near(row["auc"], h[keep].mean())
            # Count all sign sums by convolution, not by treating pairs as independent.
            diff = ranks[0] - ranks[1]
            if label == "cross_seed":
                diff -= np.sign(x[0]-x[1]).astype(int)
            counts = Counter({0: 1})
            for v in diff:
                nxt = Counter()
                for s, num in counts.items():
                    nxt[s+v] += num
                    nxt[s-v] += num
                counts = nxt
            extreme = sum(n for s, n in counts.items() if abs(s) >= abs(diff.sum()))
            assert sum(counts.values()) == 2**20 and int(row["swap_extreme"]) == extreme
            near(row["permutation_p"], extreme/2**20)
            if label == "cross_seed":
                assert extreme == 524288
                bounds = [float(row["seed_block_ci95_"+k]) for k in ("low", "high")]
                assert [round(t, 4) for t in bounds] == [.5000, .5219]
    print("PASS gap-locking scores: 19/20 matched, 211/400 full, 192/380 cross-seed; "
          "exact cross-seed swap p=0.500")


def seams(meta):
    subset = [r for r in table("robust_offgrid_models.csv") if
              (r["background"], r["role"], r["rule"]) == ("0", "weak_gap", "screened")]
    assert sorted(int(r["triplet"]) for r in subset) == list(range(32))
    with np.load(DATA / "robust_frozen.npz", allow_pickle=False) as frozen, \
         np.load(DATA / "offgrid.npz", allow_pickle=False) as off:
        means = frozen["X"]
        assert means.shape == (147, 816) and float(frozen["EPS"]) == .10
        y = off["y"][0]
        nearest = []
        for r in subset:
            i = int(r["id"])
            assert int(off["label"][i]) == 0 and i == 3*int(r["triplet"])+2
            assert int(r["n"]) == 2048 and int(r["wrong"]) <= int(r["issued"]) <= 2048
            v = (y[i]/[.05, 1.5]).ravel()
            distance = np.linalg.norm(means - v, axis=1)
            near(r["nearest_d"], distance.min(), 1.e-8)
            assert int(r["nearest"]) == distance.argmin()
            nearest.append(distance.min())
    near(min(nearest), meta["minimum_whitened_distance"])
    assert min(nearest) > .10
    n, issued, wrong = [sum(int(r[k]) for r in subset) for k in ("n", "issued", "wrong")]
    assert (n, issued, wrong) == (65536, 14691, 5185)
    assert (n, issued, wrong) == (meta["draws"], meta["issued"], meta["wrong"])
    near([meta["error"], meta["abstain"], meta["selective_error"]],
         [wrong/n, 1-issued/n, wrong/issued])
    print(f"PASS 32 external weak seams: min distance {min(nearest):.4f}; "
          f"wrong/all {wrong/n:.2%}, withheld/all {1-issued/n:.2%}, wrong/issued {wrong/issued:.2%}")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Assertions must be enabled.")
    observed = read_json(DATA / "umatilla_profile_summary.json")
    archived = read_json(DATA / "wave4_3d_summary.json")
    check_inputs(observed, archived)
    field(observed)
    blind(archived["finite_strike"])
    gap_auc()
    seams(archived["out_of_library"])
