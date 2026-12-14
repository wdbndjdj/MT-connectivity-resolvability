"""Full-profile TE, TM and tipper controls for the connectivity experiment.

Run with python -B asymmetric_test.py.  --validate-only checks the original
M000 and M013 means.  --check replays all bounds from the archived pair
distances, without a field solve.  Both checks are read-only.  No surface
value is copied from the opposite station.  Lengths are in km, rho in ohm m.
"""
import os
import sys

sys.dont_write_bytecode = True
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMBA_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["SOURCE_DATE_EPOCH"] = "0"

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import label
from scipy.sparse.linalg import spsolve
from scipy.spatial.distance import cdist, squareform
from scipy.special import ndtr

import decision
import forward_te as te
import forward_tm as tm
from design import models, periods, stations

DATA = Path(__file__).resolve().parent / "data"
SIG = np.asarray(tm.SIG)
TIP_SIG = 0.02  # dimensionless, per independent real/imaginary component
MU = tm.fv.MU
L = 96.
REF = (0, 13)
assert np.array_equal(SIG, [0.05, 1.5]) and np.array_equal(SIG, te.base.SCALES)
assert np.array_equal(stations, np.arange(-11., 12., 2.))
assert np.array_equal(periods, 10.**(np.arange(-12, 5)/4))


def obs(Z, T):
    return np.column_stack((np.log(abs(Z)**2*T/(2*np.pi*MU)), np.angle(Z, deg=True)))


class ProfileTE:
    """Neumann basis on [-L,L]; even AND odd parity about x=0.

    te.base.geometry(2L,N,x+L) integrates the shifted basis on [-L,x].
    N=2*n matches the even subspace of the archived n-mode half profile.
    A layer is (background resistivity, tuple of (x0,x1,rho), thickness).
    """

    def __init__(self, n):
        self.n = n
        self.k = np.pi*np.arange(n)/(2*L)
        self.scale = np.r_[1., np.full(n-1, np.sqrt(2.))]
        self.phi, self.dphi = self.basis(stations)
        self.grams = {}

    def basis(self, x):
        phase = np.outer(x+L, self.k)
        return self.scale*np.cos(phase), -self.scale*self.k*np.sin(phase)

    def gram(self, edge):
        if edge not in self.grams:
            self.grams[edge] = te.base.geometry(2*L, self.n, edge+L)[1]
        return self.grams[edge]

    def solve(self, T, stacks, *, derivative_check=False):
        """The modal air load and attenuated layer matching of forward_te.solve."""
        a = 2j*np.pi*MU*1.e6/T
        k = self.k
        p = np.sqrt(k*k+a/100.)
        b = np.sqrt(k*k+a/300.)

        @lru_cache(16)
        def mode(bg, rect):
            A = np.diag(k*k+a/bg)
            for lo, hi, rho in rect:
                A += a*(1./rho-1./bg)*(self.gram(hi)-self.gram(lo))
            lam, V = np.linalg.eig(A)
            return V, np.sqrt(lam)

        @lru_cache(18)
        def match(layers):
            bg, rect, thickness = layers[0]
            V, s = mode(bg, rect)
            Q = V*s
            B = match(layers[1:]) @ V if len(layers)>1 else b[:, None]*V
            decay = np.exp(-s*thickness)
            R = np.linalg.solve(Q+B, (Q-B)*decay)
            M = V+(V*decay) @ R
            N = Q-(Q*decay) @ R
            return np.linalg.solve(M.T, N.T).T

        data, tips = [], []
        max_derivative_error = 0.
        for roof, layers in stacks:
            e = np.exp(-roof*p)
            r = (p-k)/(p+k)
            g = 1+r*e**2
            A0 = np.diag(p*(1-r*e**2)/g)
            f = np.zeros(self.n, complex)
            f[0] = e[0]
            E = np.linalg.solve(match(layers)+A0, 2*p*f/g)
            sur = (1+r)*e*(E-f)/g
            sur[0] += 1.
            q = -k*sur
            q[0] = p[0]
            flux = self.phi @ q
            data.append(obs((a/1000)*(self.phi @ sur)/flux, T))
            # Profile coordinate x denotes the cross-strike y channel in T_zy.
            # q=-d_z E, z positive down. Differentiate the modes, not Z or rho.
            tip = (self.dphi @ sur)/flux
            tips.append(tip)
            if derivative_check:
                h = 1.e-3
                dx = ((self.basis(stations+h)[0]-self.basis(stations-h)[0]) @ sur)/(2*h)
                max_derivative_error = max(max_derivative_error, float(max(abs(dx/flux-tip))))
        match.cache_clear()
        mode.cache_clear()
        return np.array(data), np.array(tips), max_derivative_error


def background_bias(z, T):
    """Identical laterally uniform surface-flux correction to tm.Exterior."""
    tiny = np.array([0., 1., 3., 5., 7., 9., 11., 12.])
    y = tm.fv.solve(tiny, z, "background", T)[0]
    bias = y-tm.fv.reference("background", T)
    assert np.max(np.ptp(bias, axis=0)) < 1.e-7
    return bias.mean(axis=0)


def full_tm(x, z, rho, T, bias):
    """Assemble the original harmonic-face operator on BOTH sides of zero."""
    A, rhs = tm.operator(x, z, T, rho)
    h = spsolve(A, rhs, permc_spec="MMD_AT_PLUS_A", use_umfpack=False)
    residual = float(np.max(abs(A @ h-rhs))/np.max(abs(rhs)))
    if not residual < 1.e-8:
        raise ArithmeticError(f"TM residual {residual:g}")
    flux = 2*rho[0]*(1-h[:len(x)-1])/z[1]
    Z = np.interp(stations, (x[1:]+x[:-1])/2, flux)/1000
    return obs(Z, T)-bias, residual


def symmetric_stacks():
    """Lift only the two *input geometries* from the original catalogue."""
    out = []
    for i in REF:
        layers = []
        for rect, t in te.sections(models[i]):
            left = tuple((-hi, -lo, rho) for lo, hi, rho in reversed(rect))
            layers.append((300., left+rect, t))
        out.append((10., tuple(layers)))
    return out


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate():
    """Gate all control calculations on the two archived base-grid responses."""
    stacks = symmetric_stacks()
    ref = {}
    report = {"max_abs_tolerance": 1.e-3, "models": {}, "references": {}}
    for channel in ("te", "tm"):
        path = DATA/(channel+".npz")
        with np.load(path, allow_pickle=False) as file:
            assert np.array_equal(file["ids"][list(REF)], ["M000", "M013"])
            ref[channel] = file["y"][list(REF)]
            if channel == "te":
                assert float(file["L"]) == L
                solver = ProfileTE(2*int(file["n"]))
            else:
                assert np.array_equal(file["periods"], periods)
                assert np.array_equal(file["stations"], stations)
                xh, z = tm.mesh(1)
                assert np.array_equal(file["x"], xh) and np.array_equal(file["z"], z)
        report["references"][path.name] = sha256(path)
    x = np.r_[-xh[:0:-1], xh]
    mats = []
    for i in REF:
        half = tm.material(xh, z, models[i])
        mats.append(np.c_[half[:, ::-1], half])
    computed = {"te": [], "tm": []}
    odd = fd = res = 0.
    for T in periods:
        ys, tips, err = solver.solve(T, stacks, derivative_check=True)
        odd = max(odd, float(np.max(abs(tips+tips[:, ::-1]))))
        fd = max(fd, err)
        computed["te"].append(ys)
        bias = background_bias(z, T)
        data = [full_tm(x, z, rho, T, bias) for rho in mats]
        computed["tm"].append([v[0] for v in data])
        res = max(res, *(v[1] for v in data))
    for j, i in enumerate(REF):
        metrics = report["models"][models[i]["id"]] = {}
        for mode in computed:
            value = np.stack(computed[mode], axis=1)[j]
            delta = abs(value-ref[mode][j])
            metrics[mode] = dict(max_abs=float(delta.max()),
                                 ln_rho_a=float(delta[..., 0].max()),
                                 phase_deg=float(delta[..., 1].max()),
                                 max_abs_sigma=float(np.max(delta/SIG)))
    report.update(te_full_modes=solver.n, tm_cells=[len(x)-1, len(z)-1],
                  tipper_odd_max_abs=odd, tipper_fd_max_abs=fd, tm_residual=res)
    for mode in computed:
        report[mode+"_max_abs"] = max(m[mode]["max_abs"] for m in report["models"].values())
    report["max_abs"] = max(report["te_max_abs"], report["tm_max_abs"])
    if not (report["max_abs"] < report["max_abs_tolerance"] and odd < 1.e-8 and fd < 1.e-7):
        raise ArithmeticError(f"Failed full-domain validation: {report}")
    return report


@dataclass(frozen=True)
class Family:
    name: str
    centre: float
    widths: tuple
    tops: tuple
    endpoints: tuple


FAMILIES = (
    Family("A1", 0., (6., 6.), (9., 11.), (11.5, 13.5)),
    Family("A2", 1.5, (8., 4.), (10., 10.), (12.5, 12.5)),
    Family("A3", 0., (6., 6.), (10., 10.), (10.5, 13.5)),
)


@dataclass(frozen=True)
class Section:
    family: Family
    rho: float
    state: str

    @property
    def id(self):
        return f"{self.family.name}_R{int(self.rho)}_{self.state}"

    @property
    def connected(self):
        return self.state == "bridge"

    def stack(self):
        """One definition of the interfaces for both solvers.

        Project the inclined centre line onto half-km depth steps (end
        terraces have half width). Neighbouring 1 km thick terraces share
        a 0.5 km face. Cut a 1 km window out of this same link for host/seam.
        At each depth, trim each outer flank by exactly the amount added
        on its side of the corridor, counting ONLY the <10 ohm m material.
        """
        f = self.family
        c = f.centre
        lo, hi = f.endpoints
        count = int(2*(hi-lo))
        depths = np.linspace(lo, hi, count+1)
        faces = np.r_[-1., -1.+(2*np.arange(count)+1)/max(count, 1), 1.]
        knots = np.unique(np.r_[faces, -.5, 0., .5])
        pieces = []
        for a, b in zip(knots[:-1], knots[1:]):
            m = (a+b)/2
            mid = depths[np.searchsorted(faces, m)-1]
            cut = not self.connected and abs(m)<.5
            material = (12. if self.state == "seam" else 300.) if cut else self.rho
            pieces.append((a, b, mid, material))
        edges = sorted({10., *f.tops, *(d+5 for d in f.tops),
                        *(d-.5 for d in depths), *(d+.5 for d in depths)})
        layers = []
        for z0, z1 in zip(edges[:-1], edges[1:]):
            zc = (z0+z1)/2
            bg = 100. if zc<10. else 300.
            rect = []
            trim = [0., 0.]
            for a, b, mid, r in pieces:
                if abs(zc-mid)<.5 and r != 300.:
                    rect.append((c+a, c+b, r))
                    if r<10.:
                        trim[int(a>=0.)] += b-a
            for j, (top, width) in enumerate(zip(f.tops, f.widths)):
                if top<zc<top+5.:
                    if j == 0:
                        rect.append((c-1.-width+trim[j], c-1., self.rho))
                    else:
                        rect.append((c+1., c+1.+width-trim[j], self.rho))
                else:
                    assert trim[j] == 0.
            merged = []
            for a, b, r in sorted(rect):
                a, b = round(a, 11), round(b, 11)
                if merged and merged[-1][1:] == (a, r):
                    a = merged.pop()[0]
                assert b>a and (not merged or a>=merged[-1][1])
                merged.append((a, b, r))
            mat = (bg, tuple(merged))
            if layers and layers[-1][:2] == mat:
                layers[-1] = (*mat, layers[-1][2]+z1-z0)
            else:
                layers.append((*mat, z1-z0))
        return edges[0], tuple(layers)


# Six seam controls bracket the conductivity range rather than selecting
# cases after looking at the fields. The 18 host/bridge sections form a full
# family x resistivity x label factorial.
SECTIONS = tuple(Section(f, rho, state) for f in FAMILIES for rho in (1., 3., 9.)
                 for state in ("host", "bridge", "seam") if state!="seam" or rho!=3.)


def mesh(stacks, level):
    """One signed, interface-fitted FV mesh for all families at each level."""
    xs, zs = {0.}, {10.}
    for roof, layers in stacks:
        z0 = roof
        zs.add(z0)
        for _, rect, h in layers:
            for a, b, _ in rect:
                xs.update((abs(a), abs(b)))
            z0 += h
            zs.add(z0)

    def fitted(knots):
        pts = sorted(knots)
        segments = []
        for a, b in zip(pts[:-1], pts[1:]):
            n = int(np.ceil(8*(b-a)**.65))*level
            u = np.arange(n)/n
            segments.append(a+(b-a)*u*u*(3.-2.*u))
        return np.concatenate([*segments, [pts[-1]]])

    xp, zp = tm.fv.mesh(level, 144., 144.)
    right = np.r_[fitted(xs), xp[xp>max(xs)]]
    x = np.r_[-right[:0:-1], right]
    z = np.r_[zp[zp<min(zs)], fitted(zs), zp[zp>max(zs)]]
    assert np.all(np.diff(x)>0.) and np.all(np.diff(z)>0.)
    return x, z


def material(x, z, stack, section):
    """Fill actual signed cells, including A1's intrusion into the cover."""
    z0, layers = stack
    rho = np.full((len(z)-1, len(x)-1), 100.)
    rho[z[:-1]>=10.] = 300.
    for bg, rect, t in layers:
        iz = np.searchsorted(z, [z0, z0+t])
        assert np.array_equal(z[iz], [z0, z0+t])
        slab = rho[iz[0]:iz[1]]
        assert np.all(slab == bg)
        for a, b, r in rect:
            ix = np.searchsorted(x, [a, b])
            assert np.array_equal(x[ix], [a, b])
            slab[:, ix[0]:ix[1]] = r
        z0 += t
    connected = rho<10.
    _, ncomp = label(connected)  # four neighbours: a corner is not a connection
    assert ncomp == 2-int(section.connected) and not np.array_equal(rho, rho[:, ::-1])
    mid = (z[1:]+z[:-1])/2
    expected = sum(w*((mid>top) & (mid<top+5.))
                   for top, w in zip(section.family.tops, section.family.widths))
    assert np.max(abs(connected @ np.diff(x)-expected)) < 1.e-9
    assert abs(np.diff(z) @ connected @ np.diff(x)-60.) < 1.e-9
    assert abs(np.diff(z) @ (rho==12.) @ np.diff(x)-int(section.state=="seam")) < 1.e-9
    return rho


def period_fields(T, solver, stacks, x, z, mats):
    yt, tip, fd = solver.solve(T, stacks, derivative_check=True)
    bias = background_bias(z, T)
    ym, residual = zip(*(full_tm(x, z, rho, T, bias) for rho in mats))
    return yt, np.array(ym), tip, fd, max(residual)


def reflected(stack):
    roof, layers = stack
    return roof, tuple((bg, tuple((-b, -a, r) for a, b, r in reversed(rect)), h)
                       for bg, rect, h in layers)


def suite(level):
    """Compute each of the 24 signed sections; no period or receiver decimation."""
    stacks = [m.stack() for m in SECTIONS]
    x, z = mesh(stacks, level)
    mats = [material(x, z, s, m) for s, m in zip(stacks, SECTIONS)]
    solver = ProfileTE(384*level)
    data = []
    for it, T in enumerate(periods):
        data.append(period_fields(T, solver, stacks, x, z, mats))
        if it in (0, 4, 8, 12, 16):
            print(f"level {level}: {it+1}/{len(periods)} periods", flush=True)
    yt, ym, tips = [np.stack([v[j] for v in data], axis=1) for j in range(3)]
    checks = dict(te_full_modes=solver.n, tm_cells=[len(x)-1, len(z)-1],
                  tm_residual=max(v[4] for v in data), tipper_fd_max_abs=max(v[3] for v in data))
    assert checks["tipper_fd_max_abs"]<1.e-7
    for mode, y in (("TE", yt), ("TM", ym)):
        assert y.shape == (24, 17, 12, 2) and np.isfinite(y).all()
        assert np.max(abs(y[..., 1]))<90.
        odd = np.max(abs(y-y[:, :, ::-1])/SIG, axis=(1, 2, 3))
        checks[mode+"_min_station_asymmetry_sigma"] = float(odd.min())
        assert odd.min()>1.e-6
    assert tips.shape == (24, 17, 12) and np.isfinite(tips).all()
    if level == 1:
        # Solving the reflected geology must reverse Z and reverse AND negate T.
        ii = [1, 9, 17]
        rev = period_fields(periods[-1], solver, [reflected(stacks[i]) for i in ii],
                            x, z, [mats[i][:, ::-1] for i in ii])
        errs = [float(np.max(abs(v[ii, -1, ::-1]-sign*r)))
                for v, sign, r in zip((yt, ym, tips), (1, 1, -1), rev[:3])]
        checks["reflection_10s_max_abs"] = dict(zip(("TE", "TM", "Tzy"), errs))
        assert max(errs)<1.e-7
    return (yt, ym, tips), checks


def features(fields, tip_sigma=TIP_SIG):
    yt, ym, tip = fields
    flat = lambda y: y.reshape(len(SECTIONS), -1)
    te_x, tm_x = flat(yt/SIG), flat(ym/SIG)
    tip_x = flat(np.stack((tip.real, tip.imag), axis=-1)/tip_sigma)
    joint = np.hstack((te_x, tm_x))
    return {"TE": te_x, "TM": tm_x, "Joint": joint,
            "Joint+Tipper": np.hstack((joint, tip_x))}


def groups():
    for f in [m.name for m in FAMILIES]+["pooled"]:
        for library in ("core", "complete"):
            subset = [i for i, s in enumerate(SECTIONS) if (s.family.name == f or f == "pooled")
                      and (library=="complete" or s.state!="seam")]
            yield f, library, np.array(subset, dtype=int)


def bounds(X, subset):
    """decision.bounds with local labels, plus a nearest-template union bound.

    The worst equal-prior pair error is a minimax *lower* bound. A verified
    projected gap and an opposite-label union bound supply feasible upper
    bounds. No equality of the pair and composite risks is assumed.
    """
    a = subset[[not SECTIONS[k].connected for k in subset]]
    b = subset[[SECTIONS[k].connected for k in subset]]
    d = cdist(X[a], X[b])
    ia, ib = np.unravel_index(d.argmin(), d.shape)
    i, j = a[ia], b[ib]
    D = float(d[ia, ib])
    w, gap, hi = decision.separator(X[a], X[b])
    gap = float(gap)
    measured = float((X[b] @ w).min()-(X[a] @ w).max())
    assert abs(measured-gap)<1.e-8 and gap<=min(D, hi)+1.e-8
    lo, linear = float(ndtr(-D/2)), float(ndtr(-max(0., gap)/2))
    pair_risk = ndtr(-d/2)
    nn = min(1., float(max(pair_risk.sum(0).max(), pair_risk.sum(1).max())))
    upper = min(linear, nn)
    assert lo<=upper+1.e-12
    si, sj = SECTIONS[i], SECTIONS[j]
    return dict(n=len(subset), n_pairs=d.size, open_id=si.id, connected_id=sj.id,
                open_state=si.state, open_rho=si.rho, connected_rho=sj.rho,
                D=D, lower=lo, margin=gap, hull_hi=float(hi), linear_upper=linear,
                nn_upper=nn, upper=upper)


def diagnostics(X, subset):
    """Separate conductor identification from fixed-rho topology resolution."""
    d = cdist(X[subset], X[subset])
    rho = np.array([SECTIONS[i].rho for i in subset])
    fam = np.array([SECTIONS[i].family.name for i in subset])
    lab = np.array([SECTIONS[i].connected for i in subset])

    def closest(mask):
        i, j = np.unravel_index(np.where(mask, d, np.inf).argmin(), d.shape)
        assert mask[i, j]
        return dict(D=float(d[i, j]), error=float(ndtr(-d[i, j]/2)),
                    ids=[SECTIONS[subset[k]].id for k in (i, j)])

    rho_diff = rho[:, None] != rho
    cross = lab[:, None] != lab
    return dict(different_rho=closest(rho_diff), fixed_rho=closest(cross & ~rho_diff),
                fixed_rho_family=closest(cross & ~rho_diff & (fam[:, None]==fam)))


def summarize(fields, grid):
    modes = features(fields)
    rows = []
    detail = {}
    for family, library, subset in groups():
        for mode, X in modes.items():
            result = bounds(X, subset)
            rows.append(dict(grid=grid, noise="iid", cut=len(periods), family=family,
                             library=library, mode=mode,
                             tipper_sigma=TIP_SIG if mode=="Joint+Tipper" else "",
                             **result))
            if family == "pooled":
                detail.setdefault(library, {})[mode] = dict(**result, **diagnostics(X, subset))
    return rows, detail


def pair_table(fields):
    """Sufficient pairwise distances, including within-label nuisance pairs."""
    tip = fields[2]
    X = features(fields)
    tip = tip.reshape(len(SECTIONS), -1)
    tri = np.triu_indices(len(SECTIONS), 1)
    return dict(order="strict upper triangle in catalogue order, row-major",
                TE=cdist(X["TE"], X["TE"])[tri].tolist(),
                TM=cdist(X["TM"], X["TM"])[tri].tolist(),
                Tzy_unscaled=np.linalg.norm(tip[tri[0]]-tip[tri[1]], axis=1).tolist())


def check_saved():
    """Recover the whitened clouds up to translation and orthogonal rotation.

    For the squared distance matrix A, -H A H/2 is the centred Gram matrix.
    Replay both the closest pair and the full separating-plane optimization,
    not just the normal CDF of the distances printed in the CSV.
    """
    summary = json.loads((DATA/"asymmetric_summary.json").read_text(encoding="utf-8"))
    path = DATA/"asymmetric_bounds.csv"
    assert sha256(path)==summary["bounds_sha256"]
    for name, digest in summary["validation"]["references"].items():
        assert sha256(DATA/name)==digest
    assert summary["validation"]["max_abs"] < 1.e-3
    assert [s["id"] for s in summary["catalogue"]]==[s.id for s in SECTIONS]
    assert np.array_equal(summary["stations_km"], stations)
    assert np.array_equal(summary["periods_s"], periods)
    assert summary["noise"]["Tzy_real_imag"]==TIP_SIG
    with path.open(encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    lookup = {(r["grid"], r["family"], r["library"], r["mode"]): r for r in rows}
    assert len(lookup)==len(rows)==32*len(summary["grids"])
    n = len(SECTIONS)
    H = np.eye(n)-1./n
    max_error = 0.
    for grid, results in summary["grids"].items():
        distances = results["distances"]
        squared = {k: squareform(distances[k])**2 for k in ("TE", "TM")}
        squared["Joint"] = squared["TE"]+squared["TM"]
        squared["Joint+Tipper"] = squared["Joint"]+(squareform(distances["Tzy_unscaled"])/TIP_SIG)**2
        for mode, A in squared.items():
            eigen, V = np.linalg.eigh(-.5*H @ A @ H)
            assert eigen.min()>-1.e-8
            X = V*np.sqrt(eigen.clip(min=0.))
            for family, library, subset in groups():
                row = lookup[grid, family, library, mode]
                for k, value in bounds(X, subset).items():
                    if family=="pooled":
                        assert row[k]==str(results["pooled"][library][mode][k])
                    if isinstance(value, str):
                        assert row[k]==value
                    else:
                        max_error = max(max_error, abs(value-float(row[k])))
    if not max_error < 1.e-7:
        raise ArithmeticError(f"Distance replay mismatch {max_error:g}")
    print(f"Replayed {len(rows)} rows; primary={summary['primary_grid']}; max error={max_error:.3g}")


def output(rows, summary):
    """Only these two new data products are written; no scratch field files."""
    csv_path, json_path = DATA/"asymmetric_bounds.csv", DATA/"asymmetric_summary.json"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with csv_path.open(encoding="utf-8", newline="") as fp:
        reread = list(csv.DictReader(fp))
    assert reread == [{k: str(v) for k, v in row.items()} for row in rows]
    summary["bounds_sha256"] = sha256(csv_path)
    text = json.dumps(summary, indent=2, allow_nan=False)+"\n"
    json_path.write_text(text, encoding="utf-8", newline="\n")
    assert json.loads(json_path.read_text(encoding="utf-8")) == json.loads(text)
    for name, digest in summary["validation"]["references"].items():
        assert sha256(DATA/name) == digest


def run(validation, coarse_only):
    summary = dict(
        validation=validation, stations_km=stations.tolist(), periods_s=periods.tolist(),
        noise=dict(model="independent Gaussian errors, all stations, periods and channels",
                   ln_rho_a=float(SIG[0]), phase_deg=float(SIG[1]), Tzy_real_imag=TIP_SIG),
        geometry=dict(
            units="km, ohm m", label="4-neighbour connectivity at rho < 10",
            wing_thickness=5., corridor_width=2., cut_width=1., link_vertical_thickness=1.,
            step_height=.5, host=300., cover=100., cover_base=10., weak_seam=12.,
            conductor_area_km2=60., seam_area_km2=1.,
            trim="match subthreshold width per depth on each side of the corridor",
            families={f.name: dict(centre=f.centre, widths=f.widths, tops=f.tops,
                                  link_centre_depths=f.endpoints) for f in FAMILIES}),
        catalogue=[dict(id=s.id, family=s.family.name, rho=s.rho, state=s.state,
                        label=int(s.connected)) for s in SECTIONS],
        libraries=dict(core="18 host/bridge sections: 3 families x 3 rho x 2 labels",
                       complete="core plus 6 seams at the bracketing rho values 1 and 9",
                       pooled="all family combinations, including cross-family pairs"),
        bounds=dict(D="minimum opposite-label Euclidean distance after whitening",
                    lower="Phi(-D/2), exact worst binary pair; lower bound for minimax risk",
                    upper="min(linear_upper, nn_upper); not a point estimate",
                    linear_upper="Phi(-max(0, verified projection gap)/2)",
                    nn_upper="maximum opposite-label pair-error sum per true section, capped at 1"),
        grids={})
    all_rows = []
    base = None
    for level, grid in [(1, "coarse"), (2, "fine")]:
        fields, checks = suite(level)
        rows, detail = summarize(fields, grid)
        summary["grids"][grid] = dict(numerics=checks, pooled=detail,
                                      distances=pair_table(fields))
        all_rows.extend(rows)
        print(grid, "pooled pair errors:", {k: [round(v["lower"], 8) for v in d.values()]
                                             for k, d in detail.items()}, flush=True)
        if level==1:
            base = features(fields)
            if coarse_only:
                break
            # Publish a self-contained base-grid result before the much
            # longer refinement. The final files include both grids.
            summary["primary_grid"] = grid
            output(all_rows, summary)
        else:
            drift = {}
            for mode, X in features(fields).items():
                change = X-base[mode]
                neg = [i for i, s in enumerate(SECTIONS) if not s.connected]
                pos = [i for i, s in enumerate(SECTIONS) if s.connected]
                drift[mode] = float(cdist(change[neg], change[pos]).max())
            summary["max_cross_label_contrast_change_sigma"] = drift
    summary["primary_grid"] = grid
    output(all_rows, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--validate-only", action="store_true")
    action.add_argument("--check", action="store_true", help="replay the saved distance geometry")
    action.add_argument("--coarse-only", action="store_true", help="omit the refinement check")
    args = parser.parse_args()
    if args.check:
        check_saved()
        sys.exit(0)
    validation = validate()
    print("Symmetric validation:", validation["te_max_abs"], validation["tm_max_abs"],
          "tipper FD:", validation["tipper_fd_max_abs"], flush=True)
    if not args.validate_only:
        run(validation, args.coarse_only)
        check_saved()
