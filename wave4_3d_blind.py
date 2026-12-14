"""Wave 4: finite-strike transfer, seed-aware gap-score AUC, off-grid audit.

Run: python -B wave4_3d_blind.py. No fitted strike, post-hoc threshold,
new 3-D template, or Monte Carlo classification of 3-D data. Only the
three wave4 tables named below are written. All distances are whitened.
"""
import os
import sys

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["SOURCE_DATE_EPOCH"] = "0"

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.special import ndtr, log_ndtr, logsumexp, gammaln, hyp1f1, roots_legendre
from scipy.stats import chi2, mannwhitneyu, binomtest

import fv3d as fv
from design import models, periods, stations
from forward_tm import material
from forward_te import solve as solve_te
from fv3d_run import configs
from strike_forward import PERIOD_INDICES, TOP, MAX_WRONG, MAX_REJECT
import strike_sweep as sweep

DATA = fv.DATA
BAND = periods[list(PERIOD_INDICES)]
BASE = configs["base"]
ASPECTS = (0.6, 1., 2., 4.)
# Each row is fixed in advance: (name, open, bridge, line y/H).
# M047 has a 1 km wide, 12 ohm m basal seam. Its 0.5 km half-width
# is exactly one base cell; a 0.5 km full seam would be subcell here.
SCENARIOS = (
    ("S1_roof_1ohm", 0, 1, 0.),
    ("S2_basal_3ohm", 49, 62, 0.),
    ("S3_offset_line", 0, 13, 0.5),
    ("S4_weak_seam_3d", 47, 13, 0.),
)
IDS = sorted({i for _, o, b, _ in SCENARIOS for i in (o, b)})
POS = stations[fv.IX]
MIRROR = np.searchsorted(POS, abs(stations))
MODES = ("Joint", "TM", "TE")
BLIND = DATA / "wave4_3d_blind.csv"
AUC = DATA / "wave4_auc_unpaired.csv"
SUMMARY = DATA / "wave4_3d_summary.json"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_design():
    assert BASE == (2, 120., 1.e-8) and TOP == 10.
    assert tuple(PERIOD_INDICES) == (12, 13, 14, 15, 16)
    assert np.array_equal(POS[MIRROR], abs(stations)) and len(stations) == 12
    assert np.array_equal(fv.SIG, [.05, 1.5])
    assert len(IDS) == 6 and len(SCENARIOS) == 4
    for _, o, b, _ in SCENARIOS:
        mo, mb = models[o], models[b]
        assert (mo["label"], mb["label"]) == (0, 1)
        assert mo["rho"] == mb["rho"] == (3. if b == 62 else 1.)
        assert mb["z"] == (10. if b == 1 else 14.) and mb["g"] == 0.
        assert (mo["g"], mo["seam"]) == ((1., 12.) if o == 47 else (2., 300.))
        for m in (mo, mb):
            assert m["h"] == 1. and m["style"] == "trim"


class BlindMaxwell(fv.Maxwell):
    """Inherit the unmodified Yee/Green/GMRES solve and physical residual."""

    def delta(self, i):
        x, y, z = self.x, self.y, self.z
        s = models[i]
        # Evaluate the same trimmed polygons used for the 2-D FV catalogue.
        assert all(q in x.q for q in (s["g"]/2, 6+s["g"]/2, 1., 7.))
        assert all(q in z.q for q in (10., 15., s["z"], s["z"]+s["h"]))
        rho = material(x.q, z.q, s)
        A = np.where((z.e[:, None] > 10) & (z.e[:, None] < 15),
                     1./rho - 1./300, 0.)
        expected = 30*(1/s["rho"]-1/300) + s["g"]*s["h"]/2*(1/s["seam"]-1/300)
        assert abs(z.d @ A @ x.d - expected) < 1.e-10 and A.min() == 0.
        strike = (y.e < self.length/2).astype(float)
        if np.isfinite(self.length):
            assert abs(strike @ y.d - self.length/2) < 1.e-10
        # Quarter-cell volume weights, as in fv3d.Maxwell.delta.
        d = [(z.av @ A)[:, None, :] * (y.av @ strike)[None, :, None],
             (z.av @ A @ x.av.T)[:, None, :] * strike[None, :, None],
             (A @ x.av.T)[:, None, :] * (y.av @ strike)[None, :, None]]
        if i in (0, 13):
            original = super().delta(i)
            assert all(np.array_equal(a, b) for a, b in zip(d, original))
        return d

    def green(self, B, surface=False):
        out = super().green(B, surface)
        if surface and np.isfinite(self.length):
            E, Z = out
            self.port, self.centre_check = self.receiver(E, Z)
        return out

    def receiver(self, E, Z):
        """Both horizontal E and C components for *one* source at y=H/2.

        C_j = dz E_j - d_j Ez. Use the physical-space counterpart of
        Maxwell.green's air-side half-step correction. Test the central
        column against the original modal readout before moving off-axis.
        """
        x, y, z, g = self.x, self.y, self.z, self.g
        h = z.d[g]
        ex, ey, ez = E
        cz = ey[g] @ x.D.T - y.D @ ex[g]
        horizontal = (-y.Da @ cz, cz @ x.Da.T)
        dz_h = (ez[g] @ x.D.T, y.D @ ez[g])
        line_y = self.length/4
        assert line_y in y.q
        port = np.empty((len(POS), 2, 2), complex)  # site, E/C, x/y
        central = []
        for j, (v, xs, ys) in enumerate(((ex, x.e, y.n), (ey, x.n, y.e))):
            e = v[g] + (self.p[g] if j == self.channel else 0.)
            c = (v[g]-v[g-1])/h - dz_h[j]
            c += .5*h*(self.a*self.air*v[g] + horizontal[j])
            if j == self.channel:
                c += self.Cp
            k = np.searchsorted(ys, line_y)
            assert 0 < k < len(ys)
            w = (line_y-ys[k-1])/(ys[k]-ys[k-1])
            for l, field in enumerate((e, c)):
                # Interpolate complex fields on the two staggered lattices,
                # not impedances, phase angles or apparent resistivities.
                row = (1-w)*field[k-1] + w*field[k]
                port[:, l, j] = np.interp(POS, xs, row)
                if j == self.channel:
                    origin = field[0]
                    if j == 1:
                        origin = origin + (origin-field[1])*ys[0]**2/(ys[1]**2-ys[0]**2)
                    central.append(np.interp(POS, xs, origin))
        z0 = -self.a/1000*central[0]/central[1]
        err = np.max(abs(z0/Z-1))
        assert err < 1.e-10
        return port, float(err)


def offset_tensor(tm, te, T):
    """Zxy and -Zyx from E C^{-1}; single-source ratios are invalid here."""
    ports = np.stack([tm, te], axis=-1)  # site, E/C, component, source
    e, c = ports[:, 0], ports[:, 1]
    cond = np.linalg.cond(c)
    assert np.isfinite(cond).all() and max(cond) < 1.e3
    # Right solve without forming an inverse. C is proportional to (Hy,-Hx).
    scale = -2j*np.pi*fv.MU*1.e3/T
    z = scale*np.linalg.solve(c.swapaxes(1, 2), e.swapaxes(1, 2)).swapaxes(1, 2)
    np.testing.assert_allclose(z @ c, scale*e, rtol=1.e-11, atol=1.e-14)
    pair = np.diagonal(z, axis1=1, axis2=2)
    naive = scale*np.diagonal(e, axis1=1, axis2=2)/np.diagonal(c, axis1=1, axis2=2)
    diff = np.max(abs((fv.obs(pair, T)-fv.obs(naive, T))/fv.SIG))
    return pair, float(max(cond)), float(diff)


def independent_templates():
    """Existing refined TM; generate missing TE at the exact anchor settings."""
    with np.load(DATA/"tm_fine.npz", allow_pickle=False) as tm:
        assert list(tm["ids"]) == [m["id"] for m in models]
        assert np.array_equal(tm["periods"], periods) and np.array_equal(tm["stations"], stations)
        ytm = tm["y"][IDS][:, list(PERIOD_INDICES)]
    with np.load(DATA/"te_anchor.npz", allow_pickle=False) as te:
        L, n = int(te["L"]), int(te["n"])
        assert (L, n) == (144, 576)
        anchor = [int(k[1:]) for k in te["ids"]]
        assert anchor == [0, 1, 13]
        existing = te["y"][:, list(PERIOD_INDICES)]
    yte = np.stack([solve_te(t, L, n, IDS) for t in BAND], axis=1)
    dev = np.max(abs((yte[[IDS.index(i) for i in anchor]]-existing)/fv.SIG))
    assert dev < 1.e-7
    yte[[IDS.index(i) for i in anchor]] = existing
    ref = {(i, m): y[k] for m, y in (("TE", yte), ("TM", ytm))
           for k, i in enumerate(IDS)}
    return ref, float(dev)


def forward(length, archived):
    """Six unique sections; reuse each pair of sources for both line readouts."""
    m, extent, air = BASE
    centre, offset = {}, {}
    checks = dict(solves=0, max_residual=0., max_iterations=0, max_unknowns=0,
                  max_primary_bias_sigma=0., max_centre_relative_error=0.,
                  max_tensor_condition=0., max_single_source_difference_sigma=0.,
                  archive_comparison_scalars=0, max_archive_difference_sigma=0.)
    for t in BAND:
        ports = {}
        for mode in ("TM", "TE"):
            sim = BlindMaxwell(mode, t, m, length, extent, air)
            bias = fv.obs(sim.Zp, t)-fv.obs(fv.impedance_reference(t), t)
            checks["max_primary_bias_sigma"] = max(checks["max_primary_bias_sigma"],
                                                    float(np.max(abs(bias/fv.SIG))))
            for i in IDS:
                data, r = sim.solve(i)
                centre.setdefault((i, mode), []).append(data[MIRROR]-bias)
                checks["solves"] += 1
                for k in ("residual", "iterations", "unknowns"):
                    checks["max_"+k] = max(checks["max_"+k], r[k])
                if np.isfinite(length):
                    checks["max_centre_relative_error"] = max(
                        checks["max_centre_relative_error"], sim.centre_check)
                    if i in (0, 13):
                        ports[i, mode] = sim.port
        if np.isfinite(length):
            for i in (0, 13):
                z, cond, diff = offset_tensor(ports[i, "TM"], ports[i, "TE"], t)
                checks["max_tensor_condition"] = max(checks["max_tensor_condition"], cond)
                checks["max_single_source_difference_sigma"] = max(
                    checks["max_single_source_difference_sigma"], diff)
                for j, mode in enumerate(("TM", "TE")):
                    offset.setdefault((i, mode), []).append(fv.obs(z[MIRROR, j], t)-bias)
    for table in (centre, offset):
        for key in table:
            a = table[key] = np.stack(table[key])
            assert a.shape == (5, 12, 2) and np.isfinite(a).all()
            assert np.array_equal(a, a[:, ::-1]) and np.max(abs(a[..., 1])) < 90
    if ("TE", length) in archived:
        for mode in ("TE", "TM"):
            for j, i in enumerate((0, 13)):
                diff = (centre[i, mode]-archived[mode, length][j])/fv.SIG
                checks["archive_comparison_scalars"] += diff.size
                checks["max_archive_difference_sigma"] = max(
                    checks["max_archive_difference_sigma"], float(np.max(abs(diff))))
        assert checks["max_archive_difference_sigma"] < 1.e-7
    assert checks["solves"] == 60 and checks["max_residual"] < 1.e-6
    return centre, offset, checks


def log_half(r, sign, order):
    """Same one-dimensional half-ball integral, in log space for extreme tails.

    sweep.half_ball cuts the Gaussian at +/-12 sigma; in some short-strike
    cases even the *whole* acceptance region is outside that interval.
    Integrate the full half-ball by Gauss-Legendre quadrature. Evaluate the
    noncentral chi-square CDF by the positive Poisson mixture of gamma CDFs
    using P(a,v) = exp(-v) v**a 1F1(1;a+1;v) / Gamma(a+1).
    """
    n, d, lam = r["n"], r["template_d"], r["orthogonal_nc"]/2
    q = chi2.ppf(.95, n)
    lo, hi = max(0., d/2-np.sqrt(q)), d/2+np.sqrt(q)
    nodes, weights = roots_legendre(order)
    x = lo+(nodes+1)*(hi-lo)/2
    v = ((q-(x-d/2)**2)/2)[:, None]
    # Successive summands have ratio <= lam*v / ((k+1)*(a0+k)).
    mode_bound = np.sqrt(lam*q/2)
    K = int(np.ceil(mode_bound+12*np.sqrt(mode_bound+1)+30)) if lam else 0
    k = np.arange(K+1)
    a = (n-1)/2+k
    poisson = -lam+k*np.log(lam if lam else 1.)-gammaln(k+1)
    terms = poisson-v+a*np.log(v)-gammaln(a+1)+np.log(hyp1f1(1., a+1, v))
    cdf = logsumexp(terms, axis=1)
    if K:
        ratio = lam*q/2/((K+1)*a[-1])
        assert ratio < 1 and np.max(terms[:, -1]-cdf)-np.log1p(-ratio) < -34
    log_pdf = -.5*(x-sign*r["projected_mean"])**2-.5*np.log(2*np.pi)
    return float(logsumexp(np.log(weights*(hi-lo)/2)+log_pdf+cdf))


def full_half(r, sign, value):
    if value > 1.e-10:
        return np.log(value)
    a, b = (log_half(r, sign, q) for q in (96, 160))
    assert abs(a-b) < 2.e-7 and abs(np.exp(b)-value) < 2.e-11, (a, b, value)
    return b


def risks(actual, pair, j):
    r = sweep.risk(actual, pair, j)
    bad = full_half(r, 1-2*j, r["wrong_and_issued"])
    good = full_half(r, 2*j-1, r["good_and_issued"])
    issued = np.logaddexp(bad, good)
    assert abs(np.exp(issued)-r["pass95"]) < 2.e-8 and issued <= 1.e-12
    assert bad <= log_ndtr((1-2*j)*r["projected_mean"])+1.e-5
    return r, bad, issued


def vector(table, o, b, mode):
    modes = ("TE", "TM") if mode == "Joint" else (mode,)
    return np.stack([np.concatenate([(table[i, k]/fv.SIG).ravel() for k in modes])
                     for i in (o, b)])


def evaluate(scenario, mode, aspect, truth, reference, source):
    name, o, b, line = scenario
    actual, pair = (vector(x, o, b, mode) for x in (truth, reference))
    (a, ba, pa), (c, bc, pc) = (risks(actual, pair, j) for j in (0, 1))
    assert a["n"] == c["n"] == (240 if mode == "Joint" else 120)
    d = np.linalg.norm(actual[1]-actual[0])
    finite = np.isfinite(aspect)
    half = TOP*aspect if finite else "inf"
    bad = np.logaddexp(ba, bc)-np.log(2.)
    issued = np.logaddexp(pa, pc)-np.log(2.)
    miss, false = c["error"], a["error"]
    reject = max(a["abstain95"], c["abstain95"])
    row = dict(scenario=name, mode=mode, grid="base" if source != "2D" else "2D",
               truth_source=source, templates="2D", aspect=aspect if finite else "inf",
               half_km=half, full_km=2*half if finite else "inf",
               y_km=half*line if finite else "", y_over_H=line if finite else "",
               open_id=models[o]["id"], bridge_id=models[b]["id"],
               rho_c_ohm_m=models[o]["rho"], gap_km=models[o]["g"],
               seam_ohm_m=models[o]["seam"], n=a["n"], template_d=a["template_d"],
               matched_d=d, matched_error=ndtr(-d/2), forced_error=(miss+false)/2,
               miss=miss, false_bridge=false, abstain95=(a["abstain95"]+c["abstain95"])/2,
               issued=np.exp(issued), wrong_and_issued=np.exp(bad),
               error_if_issued=np.exp(bad-issued), log10_issued=issued/np.log(10.),
               log10_wrong_and_issued=bad/np.log(10.),
               passes_both=int(max(miss, false) <= MAX_WRONG and reject <= MAX_REJECT))
    for side, r, w, p in (("open", a, ba, pa), ("bridge", c, bc, pc)):
        row.update({side+"_"+k: r[k] for k in ("projected_mean", "orthogonal_nc", "abstain95")})
        row[side+"_wrong_and_issued"] = np.exp(w)
        row[side+"_error_if_issued"] = np.exp(w-p)
        row[side+"_log10_issued"] = p/np.log(10.)
        row[side+"_log10_wrong_and_issued"] = w/np.log(10.)
    assert 0 <= row["wrong_and_issued"] <= row["forced_error"]+1.e-9
    assert abs(row["issued"]+row["abstain95"]-1) < 2.e-8
    assert 0 <= row["error_if_issued"] <= 1.
    if source == "2D":
        assert abs(miss-false) < 1.e-10 and abs(miss-ndtr(-d/2)) < 1.e-10
        assert reject <= .050000001
    return row


def finite_strike():
    ref, anchor_error = independent_templates()
    archived = sweep.load("base")
    rows, checks, edge, centre_control = [], {}, [], []
    print("Independent 576-mode TE and refined TM templates checked.", flush=True)
    for aspect in (*ASPECTS, np.inf):
        finite = np.isfinite(aspect)
        centre, offset, stats = forward(2*TOP*aspect, archived)
        checks[str(aspect)] = stats
        for scenario in SCENARIOS:
            for mode in MODES:
                if finite:
                    data = offset if scenario[3] else centre
                    rows.append(evaluate(scenario, mode, aspect, data, ref, "3D"))
                    if scenario[3] and mode == "Joint":
                        ctrl = ("central_M000_M013", 0, 13, 0.)
                        centre_control.append(evaluate(ctrl, mode, aspect, centre, ref, "3D"))
                else:
                    # Keep the independent 2-D self-reference distinct from
                    # the infinite-strike limit of the base-grid edge operator.
                    rows.append(evaluate(scenario, mode, aspect, ref, ref, "2D"))
                    edge.append(evaluate(scenario, mode, aspect, centre, ref, "edge_inf"))
        print(f"H/zt={aspect:g}: {stats['solves']} solves, "
              f"max residual {stats['max_residual']:.3g}", flush=True)
    assert len(rows) == len({(r["scenario"], r["mode"], r["aspect"]) for r in rows}) == 60
    assert sum(c["archive_comparison_scalars"] for c in checks.values()) == 1920
    assert len(edge) == 12 and len(centre_control) == 4
    summary = dict(
        periods_s=BAND.tolist(), stations_km=stations.tolist(), sigma=fv.SIG.tolist(),
        top_km=TOP, base_grid=dict(cells_per_km=BASE[0], extent_km=BASE[1], air_S_m=BASE[2]),
        templates="Fixed independent TE 576 modes (144 km); refined TM. No 3-D fitting.",
        correction="Subtract discrete minus analytic 1-D primary in log rho and phase.",
        reference="CSV inf = independent 2-D self-test. Separate edge_inf is the 3-D solver's invariant limit.",
        off_axis="Two sources; interpolate complex E,C at H/2, take Zxy and -Zyx from E C^-1.",
        hypotheses={name: dict(open=models[o], bridge=models[b], y_over_H=y)
                    for name, o, b, y in SCENARIOS},
        probabilities="Equal truth weights. Miss and false_bridge are forced class errors. "
                      "wrong_and_issued is per draw; error_if_issued divides by pooled issuance.",
        residual_screen="Pass iff min squared whitened residual <= chi2.ppf(0.95,n); no parameters fit.",
        tail_policy="strike_sweep.risk; log-space full half-ball for mass <=1e-10. "
                    "Use log10 columns when probabilities round to 0 or 1.",
        passes_both="Each truth has forced error <=0.05 and rejection <=0.10.",
        max_te_anchor_difference_sigma=anchor_error, checks_by_aspect=checks,
        finite_solves=sum(checks[str(x)]["solves"] for x in ASPECTS),
        invariant_solves=checks["inf"]["solves"],
        max_residual=max(c["max_residual"] for c in checks.values()),
        joint=[r for r in rows if r["mode"] == "Joint"],
        central_pair_joint_control=centre_control, edge_infinite_control=edge)
    return rows, summary


BOOT_SEED, BOOT_REPS = 20261214, 100000


def bootstrap(h):
    """Percentile CIs. Never treat n^2 pair comparisons as independent.

    Primary bootstrap resamples seed blocks. Distinct-seed products never
    include duplicates of the same original noise seed. In the full statistic
    retain the design's 1/n within-seed weight rather than accidentally
    doubling it through bootstrap collisions. The separate marginal bootstrap
    deliberately breaks pairing and is only a sensitivity reference.
    """
    n = len(h)
    rng = np.random.default_rng(BOOT_SEED)
    prob = np.full(n, 1/n)
    x, y = (rng.multinomial(n, prob, size=BOOT_REPS).astype(float) for _ in range(2))
    within = h.diagonal()
    def offdiag(a, b):
        weights = a*b
        den = n*n-weights.sum(axis=1)
        assert den.min() > 0
        return (((a @ h)*b).sum(axis=1)-weights @ within)/den
    paired_cross = offdiag(x, x)
    paired_full = ((n-1)*paired_cross + x @ within/n)/n
    independent_full = ((x @ h)*y).sum(axis=1)/(n*n)
    independent_cross = offdiag(x, y)
    return np.quantile([paired_full, paired_cross, independent_full, independent_cross],
                       [.025, .975], axis=1).T


def exact_swaps(contributions):
    """Zero-centered rank statistic times two; all 2^20 within-seed swaps."""
    dist = np.array([0], dtype=np.int32)
    for c in contributions:
        dist = np.concatenate((dist+c, dist-c))
    assert len(dist) == 1 << len(contributions)
    return int(np.count_nonzero(abs(dist) >= abs(contributions.sum())))


def auc_audit():
    rows = read_csv(DATA/"inversion_ensemble_20seeds.csv")
    by_key = {(r["truth"], int(r["noise_seed"])): r for r in rows}
    seeds = sorted({k[1] for k in by_key})
    n = len(seeds)
    assert n == 20 and len(by_key) == len(rows) == 40
    for seed in seeds:
        op, br = (by_key[k, seed] for k in ("open", "bridge"))
        assert (op["case"], br["case"]) == ("M143", "M111")
        # Subtracting different synthetic means can change the last bit.
        assert abs(float(op["noise_wrms"])-float(br["noise_wrms"])) < 1.e-14
    output = []
    for score in ("delta_wrms", "delta_chi2"):
        key = score.removeprefix("delta_")
        def value(truth, seed):
            r = by_key[truth, seed]
            v = float(r[score])
            assert abs(v-(float(r["locked_"+key])-float(r["l2_"+key]))) < 1.e-10
            return v
        o, b = (np.array([value(k, s) for s in seeds]) for k in ("open", "bridge"))
        h = (b[:, None] > o).astype(float)
        assert len(np.unique(np.r_[b, o])) == 2*n  # no pooled ties
        wins = int(h.sum())
        diag = int(np.trace(h))
        assert (wins, diag, wins-diag) == (211, 19, 192)
        u, p_mw = mannwhitneyu(b, o, alternative="two-sided", method="exact")
        assert u == wins
        # U is a pooled rank sum minus a constant. Under a label swap
        # each rank difference flips; the corresponding diagonal contrast
        # flips too. Removing that contrast gives the cross-seed statistic.
        rb, ro = np.argsort(np.argsort(np.r_[b, o])).reshape(2, n)
        rank_diff = rb-ro
        diag_diff = np.sign(b-o).astype(int)
        intervals = bootstrap(h)
        for j, (which, count, total, contrib) in enumerate((
                ("full", wins, n*n, rank_diff),
                ("cross_seed", wins-diag, n*(n-1), rank_diff-diag_diff))):
            assert sum(contrib) == 2*count-total
            extreme = exact_swaps(contrib)
            assert extreme == (38 if j == 0 else 524288)
            low, high = intervals[j]
            lo0, hi0 = intervals[j+2]
            assert 0 <= low <= count/total <= high <= 1 and lo0 < .5 < hi0
            output.append(dict(score=score, comparison=which, n_seeds=n, pairs=total,
                               wins=count, ties=0, auc=count/total, same_seed_wins=diag,
                               same_seed_pairs=n, seed_correlation=np.corrcoef(b, o)[0, 1],
                               mw_u_independence_reference=int(u) if not j else "",
                               mw_p_independence_reference=p_mw if not j else "",
                               swap_extreme=extreme, swap_total=2**n, permutation_p=extreme/2**n,
                               bootstrap_reps=BOOT_REPS, bootstrap_seed=BOOT_SEED,
                               seed_block_ci95_low=low, seed_block_ci95_high=high,
                               independent_ci95_low=lo0, independent_ci95_high=hi0))
    return output, dict(
        open="M143", bridge="M111", seeds=seeds, direction="locked minus L2; higher predicts bridge",
        same_seed_sign_p=binomtest(19, 20, p=.5, alternative="two-sided").pvalue,
        inference="Two-sided exact within-seed label swaps test exchangeability, not predictive utility. "
                  "Full Mann-Whitney exact p treats classes as independent for reference only. "
                  "The 380 comparisons exclude common noise but still share individual scores.",
        bootstrap="95% percentile; seed blocks resampled together; preserve 1/20 diagonal weight "
                  "for full and exclude all equal original seeds for cross. Independent columns "
                  "resample each class separately as a sensitivity check only.",
        interpretation="Near-chance cross-seed discrimination does not imply equality of paired scores. "
                       "19/20 same-seed contrasts favor the bridge. Non-rejection is not equivalence.",
        results=output)


def offgrid_audit():
    from robust import Selective
    from robust_offgrid import SEED, N
    details = read_csv(DATA/"robust_offgrid_models.csv")
    def target(row):
        return (row["background"], row["role"], row["rule"]) == ("0", "weak_gap", "screened")
    rows = [r for r in details if target(r)]
    by_id = {int(r["id"]): r for r in rows}
    assert len(rows) == len(by_id) == 32 and set(by_id) == set(range(2, 96, 3))
    n, issued, wrong = (sum(int(r[k]) for r in rows) for k in ("n", "issued", "wrong"))
    assert (n, issued, wrong) == (65536, 14691, 5185)
    rates = dict(error=wrong/n, abstain=1-issued/n, selective_error=wrong/issued)
    [agg] = [r for r in read_csv(DATA/"robust_offgrid.csv") if target(r)]
    assert [int(agg[k]) for k in ("n", "issued", "wrong")] == [n, issued, wrong]
    assert all(abs(float(agg[k])-v) < 1.e-14 for k, v in rates.items())

    # Recompute 32 x 147 distances and reproduce all reference weak-seam
    # decisions, consuming the original stream in its exact catalogue order.
    rule = Selective()
    eps = float(rule.f["EPS"])
    assert rule.X.shape == (147, 816) and eps == .10 and N == 2048
    with np.load(DATA/"offgrid.npz", allow_pickle=False) as data:
        Y, ids, labels = data["y"][0], data["ids"], data["label"]
    assert Y.shape == (96, 2, 17, 12, 2)
    rng = np.random.default_rng(SEED)
    distances = []
    for i in range(len(Y)):
        noise = rng.standard_normal((N, 816))
        if i not in by_id:
            continue
        row = by_id[i]
        assert int(row["triplet"]) == i//3 and int(row["label"]) == labels[i] == 0
        mu = (Y[i]/fv.SIG).ravel()
        d = np.linalg.norm(rule.X-mu, axis=1)
        k = d.argmin()
        assert k == int(row["nearest"]) and abs(d[k]-float(row["nearest_d"])) < 1.e-11
        assert d[k] > eps
        distances.append(dict(model=str(ids[i]), nearest=str(rule.f["ids"][k]), distance=d[k]))
        pred, _ = rule.rank(*rule.scores(mu+noise))
        ni, nw = int(np.sum(pred >= 0)), int(np.sum(pred == 1))
        assert (N, ni, nw) == tuple(int(row[k]) for k in ("n", "issued", "wrong"))
        assert 0 <= nw <= ni <= N
        assert abs(float(row["error"])-nw/N) < 1.e-14
        assert abs(float(row["abstain"])-(1-ni/N)) < 1.e-14
        assert ni and abs(float(row["selective_error"])-nw/ni) < 1.e-14
    nearest = min(distances, key=lambda t: t["distance"])
    assert abs(nearest["distance"]-float(agg["min_distance"])) < 1.e-11
    assert (nearest["model"], nearest["nearest"]) == ("B31_2", "M042")

    # robust_results is *in*-library and cannot supply the off-grid denominator.
    controls = {}
    for r in read_csv(DATA/"robust_results.csv"):
        if (r["library"], r["method"], r["panel"]) != ("full", "screened", "seam12"):
            continue
        total = int(r["nmodels"])*int(r["n"])
        ni = round(total*(1-float(r["abstain"])))
        nw = round(total*float(r["error"]))
        assert total == 18*16384 and abs(nw/ni-float(r["selective_error"])) < 1.e-13
        assert abs(nw/total-float(r["error"])) < 1.e-13
        assert abs(1-ni/total-float(r["abstain"])) < 1.e-13
        controls[r["test"]] = dict(draws=total, issued=ni, wrong=nw, error_if_issued=nw/ni)
    assert set(controls) == {"coarse", "fine"}
    return dict(background=0, role="weak_gap", rule="screened", models=len(rows),
                draws_per_model=N, replay_seed=SEED, draws=n, issued=issued, wrong=wrong,
                withheld=n-issued, correct_issued=issued-wrong, **rates,
                radius=eps, minimum_whitened_distance=nearest["distance"], closest=nearest,
                outside_radius=len(distances), distances=distances,
                source="robust_offgrid_models.csv, checked against robust_offgrid.csv and frozen-rule replay.",
                robust_results_in_library_seam12_only=controls,
                scope="All 32 reference-background weak gaps are outside the 0.10 ball of every "
                      "candidate; no in-library guarantee is inferred for them.")


def csv_bytes(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("utf-8")


def sha(content):
    return hashlib.sha256(content).hexdigest()


def main():
    if not __debug__:
        raise RuntimeError("Run without -O: verification assertions are required.")
    check_design()
    auc_rows, auc = auc_audit()
    grid = offgrid_audit()
    print("AUC 211/400, cross-seed 192/380; 65,536 weak-gap draws replayed.", flush=True)
    blind_rows, strike = finite_strike()
    payload = {BLIND: csv_bytes(blind_rows), AUC: csv_bytes(auc_rows)}
    summary = dict(
        finite_strike=strike, auc=auc, out_of_library=grid,
        provenance=dict(script_sha256=sha(Path(__file__).read_bytes()),
                        python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                        table_sha256={p.name: sha(content) for p, content in payload.items()}))
    payload[SUMMARY] = (json.dumps(summary, indent=2, allow_nan=False,
                                   default=lambda v: v.item())+"\n").encode("utf-8")
    # Materialize only after every analysis and serialization check succeeded.
    for path, content in payload.items():
        path.write_bytes(content)
        assert path.read_bytes() == content
    assert len(read_csv(BLIND)) == 60 and len(read_csv(AUC)) == 4
    saved = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert saved["out_of_library"]["wrong"] == 5185
    assert saved["finite_strike"]["finite_solves"] == 240
    print("PASS: 60 blind/reference rows, 4 AUC rows, 32 off-grid distances; all outputs reopened.")


if __name__ == "__main__":
    main()
