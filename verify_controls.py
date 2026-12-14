"""Read-only replication of the magnetic, image and asymmetric controls.

Use stored fields, predictions and distances; never call an inversion or field
solver. The bounds check evaluates the saved supports, not a new support search.
"""
import os
import sys
sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["SOURCE_DATE_EPOCH"] = "0"

import csv
import hashlib
import json
from heapq import heapify, heappop, heappush
from pathlib import Path

import numpy as np
from scipy.special import ndtr, roots_legendre
from scipy.spatial.distance import cdist, squareform

from decision import separator
from robust import Selective

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CASES = ("M143", "M111")
SIGMA = np.array([.05, 1.5])


def rows(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def archive(name):
    with np.load(DATA / (name + ".npz"), allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(saved, computed, tol=1.e-8):
    assert abs(float(saved) - float(computed)) <= tol, (saved, computed)


def tipper_files():
    info = json.loads((DATA / "tipper_summary.json").read_text(encoding="utf-8"))
    z = archive("tipper_responses")
    # The public pilot files have translated docstrings/comments only. Keep the
    # unaltered numerical archive's original digests as well as the release ones.
    translations = {
        "pilot/mt2d_pair.py": (
            "77fa8f09e48252ebd45253e96509ecdfca1904db3085041d6c0568e87858acfb",
            "908366c01c611fde5a24f4ca3126a9b7ba46268ae86519f4a55f603e0131b8c9"),
        "pilot/tm_fv.py": (
            "b55f8cb6518b63839287537f52466382547bec3894f05903f3fda3aaef830c94",
            "1a70ec4d1080e82d60451ae99de795bba10a0e7c1d1828770a7e23c2f7415a0c"),
    }
    for name, sha in info["provenance"]["sha256"].items():
        assert digest((ROOT if name.endswith(".py") else DATA) / name) == sha, name
    for name, sha in info["provenance"]["input_sha256"].items():
        actual = digest(ROOT / name)
        assert actual == sha or translations.get(name) == (sha, actual), name
    original = json.loads(z["input_sha256"].item())
    assert original.items() <= info["provenance"]["input_sha256"].items()
    checks = rows("tipper_validation")
    assert len(checks) == info["validation_rows"] == 56 and info["checks"]["all_passed"]
    maxima = {}
    for r in checks:
        value = float(r["value"])
        assert r["passed"] == "True" and 0 <= value <= float(r["threshold"])
        maxima[r["test"]] = max(value, maxima.get(r["test"], 0.))
    assert maxima == info["checks"]["maxima"]
    t = z["Tzy"]
    assert t.shape == (147, 17, 12) and tuple(z["covers"]) == (80., 120.)
    assert np.array_equal(z["y"], np.stack([t.real, t.imag], axis=-1))
    assert np.allclose(t, z["Hz"] / z["Hy"], rtol=0, atol=1.e-14)
    for field in (t, z["Tzy_coarse"], z["Tzy_cover"]):
        assert np.max(abs(field + field[..., ::-1])) == 0.
    assert not z["one_d"].any() and not z["center"].any()
    close(maxima["mesh_max_abs_delta_Tzy"], np.max(abs(t - z["Tzy_coarse"])), 1.e-15)
    return z


def impedance_sq(y, shift):
    """Apply a Cholesky inverse independently to each 17-period site series."""
    cov = SIGMA[0]**2 * np.eye(17) + shift**2
    white = np.linalg.solve(np.linalg.cholesky(cov), y[..., 0])
    flat = np.c_[white.reshape(len(y), -1), (y[..., 1] / SIGMA[1]).reshape(len(y), -1)]
    return cdist(flat, flat, "sqeuclidean")


def support_risk(row, dist, idx, nodes, weights):
    """Reintegrate the specified triple in its own contrast plane over +/-10."""
    i, j, k = (idx[row["support_" + s]] for s in "ijk")
    g, a, b = (float(row[s]) for s in "gab")
    close(dist[i, j], np.hypot(g, a))
    close(dist[i, k], np.hypot(g, b))
    close(dist[j, k], abs(b - a))
    p = np.array([float(row["prior_" + s]) for s in "ijk"])
    close(p.sum(), 1., 1.e-12)
    assert g > 0 and np.all(p > 0)
    y = nodes[None, :] + np.array([[0.], [a], [b]])
    h = g / 2 - np.logaddexp(np.log(p[1]/p[0]) + a*y - a*a/2,
                             np.log(p[2]/p[0]) + b*y - b*b/2) / g
    h[0] *= -1
    h[1:] -= g
    err = ndtr(h) @ weights
    for s, risk in zip("ijk", err):
        close(row["error_" + s], risk)
    close(row["three_bayes"], p @ err)
    assert float(row["three_lower"]) <= float(row["three_bayes"]) <= float(row["three_upper"])


def tipper_bounds(z):
    table = rows("tipper_bounds")
    assert len(table) == 675
    index = {(r["grid"], r["cover_ohm_m"], r["library"], r["target"],
              float(r["sigma_s"]), r["mode"], float(r["sigma_T"])): r for r in table}
    assert len(index) == len(table)
    # Composite quadrature with independent uniform panels and Gaussian weights.
    x, w = roots_legendre(20)
    nodes = (np.arange(-9.875, 10., .25)[:, None] + x[None, :] / 8).ravel()
    weights = np.tile(w / 8, 80) * np.exp(-nodes**2 / 2) / np.sqrt(2*np.pi)
    fine = (archive("te_check")["y"], archive("tm_fine")["y"], z["Tzy"])
    base = [(z["te_cover"][k], z["tm_cover"][k], z["Tzy_cover"][k]) for k in (0, 1)]
    base.insert(1, (archive("te")["y"], archive("tm")["y"], z["Tzy_coarse"]))
    pooled = tuple(np.concatenate(x) for x in zip(*base))
    groups = [("fine", "100.0", fine)] + [
        ("coarse", cover, arrays) for cover, arrays in
        zip(("80.0", "100.0", "120.0", "unknown"), [*base, pooled])]
    core = np.flatnonzero(np.arange(147) % 49 < 16)
    assert np.array_equal(core, z["core_indices"])
    cases = [("core", "any", core), ("core", "basal", core),
             ("complete", "any", np.arange(147))]
    count = 0
    for grid, cover, (te, tm, t) in groups:
        n = len(t)
        fields = np.stack((t.real, t.imag), -1).reshape(n, -1)
        magnetic = cdist(fields, fields, "sqeuclidean")
        ids = [f"{i}@{c}" for c in (80, 100, 120) for i in z["ids"]] if n > 147 else list(z["ids"])
        idx = {name: i for i, name in enumerate(ids)}
        for shift in (0., .1, .2):
            e, h = impedance_sq(te, shift), impedance_sq(tm, shift)
            for sigma in (.02, .03, .05):
                u = magnetic / sigma**2
                for mode, sq in (("TE", e), ("TM", h), ("Tipper", u), ("Joint", e+h),
                                 ("Joint+Tipper", e+h+u)):
                    dist = np.sqrt(sq)
                    for lib, target, members in cases:
                        r = index[grid, cover, lib, target, shift, mode, sigma]
                        sel = np.concatenate([members + j for j in range(0, n, 147)])
                        y = sel % 49 == 13 if target == "basal" else z["labels"][sel % 147].astype(bool)
                        cross = dist[np.ix_(sel[~y], sel[y])]
                        a, b = np.unravel_index(cross.argmin(), cross.shape)
                        i, j = sel[~y][a], sel[y][b]
                        assert int(r["n_templates"]) == len(sel) and int(r["cut"]) == 17
                        assert (r["open_id"], r["connected_id"]) == (ids[i], ids[j])
                        close(r["D"], dist[i, j])
                        close(r["pair_lower"], ndtr(-dist[i, j]/2))
                        close(r["pair_D_tipper"], np.sqrt(u[i, j]) if "Tipper" in mode else 0.)
                        support_risk(r, dist, idx, nodes, weights)
                        close(r["minimax_lower"], max(float(r[k]) for k in ("pair_lower", "three_lower")))
                        close(r["linear_upper"], ndtr(-max(0., float(r["margin"]))/2))
                        limits = [float(r[k]) for k in ("linear_upper", "grouped_upper",
                                                       "cover_selection_upper") if r[k]]
                        close(r["minimax_upper"], min(limits))
                        assert 0 <= float(r["minimax_lower"]) <= float(r["minimax_upper"]) + 1.e-10 <= .500000001
                        count += 1
    assert count == len(index)
    print("PASS tipper: 147 models, 56 checks; 675 distances, support risks and bound summaries")


def bottleneck(rho, k):
    """Minimax Dijkstra on the half grid; reflect the least-cost half path."""
    queue = [(float(v), i, 0) for i, v in enumerate(rho[:, 0])]
    visited = set()
    # Rows are ordered by depth, not by cost.
    heapify(queue)
    while queue:
        v, i, j = heappop(queue)
        if (i, j) in visited:
            continue
        if j == k:
            return v
        visited.add((i, j))
        for a, b in ((i-1, j), (i+1, j), (i, j-1), (i, j+1)):
            if 0 <= a < len(rho) and 0 <= b <= k and (a, b) not in visited:
                heappush(queue, (max(v, float(rho[a, b])), a, b))
    raise AssertionError("No path")


def scores(opened, bridged):
    wins = sum(b > a for a in opened for b in bridged)
    ties = sum(b == a for a in opened for b in bridged)
    low, high = max(min(opened), min(bridged)), min(max(opened), max(bridged))
    hits = [sum(low <= x <= high for x in group) for group in (opened, bridged)]
    cuts = sorted(set(opened + bridged))
    cuts.insert(0, np.nextafter(cuts[0], -np.inf))
    def assess(c):
        fp, fn = sum(x > c for x in opened), sum(x <= c for x in bridged)
        return fp+fn, abs(fp-fn), c, fp, fn
    wrong, _, cut, fp, fn = min(map(assess, cuts))
    return dict(auc=(wins+ties/2)/400, wins=wins, ties=ties, comparisons=400,
                best_cut_gt=cut, best_fp=fp, best_fn=fn, best_errors=wrong,
                best_error_rate=wrong/40, overlap_low=low, overlap_high=high,
                overlap_open=hits[0], overlap_bridge=hits[1], overlap_fraction=sum(hits)/40,
                paired_bridge_higher=sum(b > a for a, b in zip(opened, bridged)))


def images():
    records = rows("inversion_ensemble_20seeds")
    result = rows("inversion_ensemble_summary")
    z = archive("inversion_l1_constrained_demo")
    data = {(r["case"], int(r["noise_seed"])): r for r in records}
    seeds = list(range(18, 38))
    assert len(data) == len(records) == 40 and len(result) == 2
    assert list(z["seeds"]) == seeds and tuple(z["case"]) == CASES
    assert list(z["methods"]) == ["l2", "l1", "locked"] and z["gap_floor"] == 100
    assert np.array_equal(z["scales"], SIGMA) and z["epsilon"] == .05
    x, depth = z["x_edges_half"], z["z_edges"]
    k = np.searchsorted(x, 3., side="right")-1
    gap = (depth[1:, None] <= 15) & (x[None, 1:] <= 1)
    assert gap.sum() == 40 and np.array_equal(z["gap_mask"], np.c_[gap[:, ::-1], gap])
    rule = Selective()
    means = np.stack([archive(f)["y"][[143, 111]] for f in ("te_check", "tm_fine")], 1)
    np.testing.assert_allclose(means, z["truth_mean"], atol=1.e-12, rtol=0)
    for seed in seeds:
        noise = np.random.default_rng(seed).standard_normal(means.shape[1:])
        obs = means + noise*SIGMA
        calls, flags = rule.predict(obs)
        assert np.all(calls == -1) and flags["mixed"].all() and not flags["far"].any()
        if seed == 18:
            assert np.array_equal(obs, z["observation"])
        models = z[f"log_models_{seed}"]
        pred = z[f"predictions_{seed}"]
        assert models.shape == (2, 3, 308) and pred.shape == (2, 3, 2, 17, 12, 2)
        for i, case in enumerate(CASES):
            r = data[case, seed]
            assert r["screened147"] == "abstain" and r["reason"] == "mixed"
            assert r["truth"] == ("open", "bridge")[i] and int(r["n_data"]) == 816
            close(r["fit_cover"], np.exp(obs[i, :, :9, :, 0].mean()))
            close(r["noise_wrms"], np.sqrt(np.mean(noise**2)))
            close(r["locked_alpha"], r["l2_alpha"], 0.)
            assert r["locked_stop"] == "fixed_alpha"
            for j, method in enumerate(z["methods"]):
                prefix = method + "_"
                resid = (pred[i, j] - obs[i]) / SIGMA
                wrms = np.sqrt(np.mean(resid**2))
                close(r[prefix+"wrms"], wrms)
                close(r[prefix+"chi2"], np.sum(resid**2))
                for jmode, mode in enumerate(("te", "tm")):
                    close(r[prefix+"wrms_"+mode], np.sqrt(np.mean(resid[jmode]**2)))
                grid = np.exp(models[i, j]).reshape(len(depth)-1, len(x)-1)
                if seed == 18:
                    assert np.allclose(np.c_[grid[:, ::-1], grid], z["rho_"+method][i])
                rho = grid[depth[1:] <= 15]
                path = bottleneck(rho, k)
                close(r[prefix+"path_rho"], path)
                close(r[prefix+"min_centre"], min(rho[:, 0]))
                assert r[prefix+"call"] == ("bridge" if path < 10 else "open")
                if method == "locked":
                    close(r["locked_gap_min"], grid[gap].min())
                    assert grid[gap].min() >= 100 - 1.e-9
                    assert int(r["locked_n_active"]) == np.sum(grid[gap] <= 100 + 1.e-8)
                else:
                    assert int(r[prefix+"within_tol"]) == (abs(wrms-1.02) <= .004)
            for name in ("wrms", "chi2"):
                close(r["delta_"+name], float(r["locked_"+name])-float(r["l2_"+name]))
    for case, summary in zip(CASES, result):
        assert summary["case"] == case
        group = [data[case, seed] for seed in seeds]
        assert summary["truth"] == group[0]["truth"]
        for key, value in dict(n=20, seed_first=18, seed_last=37, target_wrms=1.02,
                               tolerance=.004, epsilon=.05, gap_floor=100.,
                               true_path_rho=12. if case=="M143" else 9.).items():
            close(summary[key], value)
        for method, expected in (("l2", 9), ("l1", 7), ("screened", 0)):
            key = "screened147" if method == "screened" else method + "_call"
            calls = [r[key] for r in group]
            assert calls.count("bridge") == expected
            for name in ("bridge", "open", "abstain", "wrong"):
                call = ("bridge" if case == "M143" else "open") if name == "wrong" else name
                close(summary[method+"_"+name], calls.count(call))
                close(summary[method+"_"+name+"_rate"], calls.count(call)/20)
            if method != "screened":
                misses = [int(r["noise_seed"]) for r in group if r[method+"_within_tol"] == "0"]
                assert misses == [26, 31] and int(summary[method+"_within_tol"]) == 18
                assert all(data[CASES[0], n][key] == data[CASES[1], n][key] for n in seeds)
        for key in ("l2_wrms", "l2_path_rho", "l1_wrms", "l1_path_rho",
                    "locked_wrms", "delta_wrms", "delta_chi2"):
            values = [float(r[key]) for r in group]
            q = np.percentile(values, [0, 25, 50, 75, 100])
            for label, value in zip(("min", "q1", "median", "q3", "max", "iqr"), [*q, q[3]-q[1]]):
                close(summary[key+"_"+label], value, 1.e-10)
    for key in ("delta_wrms", "delta_chi2"):
        groups = [[float(data[c, seed][key]) for seed in seeds] for c in CASES]
        stats = scores(*groups)
        assert stats["auc"] == .5275 and stats["best_errors"] == 18
        assert stats["overlap_fraction"] == .95 and stats["paired_bridge_higher"] == 19
        for row in result:
            for label, value in stats.items():
                close(row[key+"_"+label], value, 1.e-12)
    print("PASS ensemble: 40 observations, 120 archived fits, 40 abstentions; both AUCs 0.5275")


def asymmetry():
    info = json.loads((DATA / "asymmetric_summary.json").read_text(encoding="utf-8"))
    assert digest(DATA / "asymmetric_bounds.csv") == info["bounds_sha256"]
    v = info["validation"]
    for name, value in v["references"].items():
        assert digest(DATA / name) == value
    for mode, expected in (("te", "6.98e-12"), ("tm", "7.83e-11")):
        err = max(r[mode]["max_abs"] for r in v["models"].values())
        assert v[mode+"_max_abs"] == err and f"{err:.2e}" == expected
    assert "coarse" in info["grids"] and info["noise"]["Tzy_real_imag"] == .02
    catalogue = info["catalogue"]
    n = len(catalogue)
    assert n == 24 and sum(r["label"] for r in catalogue) == 9
    records = [r for r in rows("asymmetric_bounds") if r["grid"] == "coarse"]
    index = {(r["family"], r["library"], r["mode"]): r for r in records}
    assert len(records) == len(index) == 32
    distances = info["grids"]["coarse"]["distances"]
    sq = {mode: squareform(distances[mode])**2 for mode in ("TE", "TM")}
    sq["Joint"] = sq["TE"] + sq["TM"]
    sq["Joint+Tipper"] = sq["Joint"] + (squareform(distances["Tzy_unscaled"]) / .02)**2
    h = np.eye(n) - np.ones((n, n))/n
    for mode, mat in sq.items():
        # Recover the centred cloud up to an isometry, without a field solve.
        eigen, vec = np.linalg.eigh(-.5 * h @ mat @ h)
        assert eigen.min() > -1.e-8
        points = vec * np.sqrt(np.maximum(0., eigen))
        for fam in ("A1", "A2", "A3", "pooled"):
            for lib in ("core", "complete"):
                r = index[fam, lib, mode]
                assert r["cut"] == "17" and r["noise"] == "iid"
                idx = [j for j, row in enumerate(catalogue)
                       if (fam == "pooled" or row["family"] == fam)
                       and (lib == "complete" or row["state"] != "seam")]
                a, b = [[j for j in idx if catalogue[j]["label"] == y] for y in (0, 1)]
                cross = np.sqrt(mat[np.ix_(a, b)])
                assert int(r["n"]) == len(idx) and int(r["n_pairs"]) == cross.size
                i, j = np.unravel_index(cross.argmin(), cross.shape)
                assert r["open_id"] == catalogue[a[i]]["id"]
                assert r["connected_id"] == catalogue[b[j]]["id"]
                close(r["D"], cross.min())
                risk = ndtr(-cross/2)
                close(r["lower"], risk.max())
                normal, _, _ = separator(points[a], points[b])
                margin = min(points[b] @ normal) - max(points[a] @ normal)
                close(r["margin"], margin, 1.e-7)
                linear = ndtr(-max(0., margin)/2)
                nearest = min(1., max(risk.sum(0).max(), risk.sum(1).max()))
                close(r["linear_upper"], linear, 1.e-7)
                close(r["nn_upper"], nearest)
                close(r["upper"], min(linear, nearest), 1.e-7)
    print("PASS asymmetric controls: all 32 base-grid intervals from saved distances")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Assertions must be enabled.")
    tipper_bounds(tipper_files())
    images()
    asymmetry()
