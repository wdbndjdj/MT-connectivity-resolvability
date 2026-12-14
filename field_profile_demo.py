"""Real Umatilla MT profile: image two modes, test a local link, allow abstention.

From MT-connectivity-GJI, with the paper's Python environment:
    python -B field_profile_demo.py                 # rebuild the three data products
    python -B field_profile_demo.py --replay        # read-only: archive -> fits
    python -B field_profile_demo.py --replay-refined  # also repeat doubled-grid tests
    python -B field_profile_demo.py --check         # solver tests only

No synthetic observation, class label, template or imputed period enters these
inversions. The field operators generalize smooth_operators.te_period and
tm_period to a full (not mirrored) line with unknown surface resistivity. The
original paper uses cosine Galerkin TE and finite-volume TM, not two FV solves.
The absolute and competing-path screens are diagnostics, not calibrated field
error rates. This is one survey, not independent ground truth for connectivity.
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
import io
import json
import re
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import scipy
from scipy.ndimage import label
from scipy.sparse.linalg import splu
from scipy.special import ndtri
from scipy.stats import ncx2

import smooth_operators as so
from field import DATA, FACTOR, OFFLINE_SHA, SHA, digest, table
from inversion_ensemble import box_step
from robust import ALPHA, EPS

ARCHIVE = DATA / "source" / "edis.zip"
CSV = DATA / "umatilla_profile_demo.csv"
MODELS = DATA / "umatilla_profile_models.npz"
SUMMARY = DATA / "umatilla_profile_summary.json"
ERRORS = ("reported", "5pct", "10pct")
FLOORS = np.array([[0., 0.], [.05, 1.43], [.10, 2.86]])
PENALTIES = ("L2", "L1_IRLS")
CASES = ("free", "connected", "disconnected")
MU = so.tm.fv.MU
HOST = 100.0
QMAX = .20
LIMITS = np.log([.05, 5000.])
TV_EPS = .05
CHI_QUANTILE = .999


def require(test, message):
    if not test:
        raise ValueError(message)


def dms(s):
    d, m, sec = map(float, s.split(":"))
    return d + np.sign(d)*(m/60 + sec/3600)


def source():
    """Read all four complex components in memory. Check both off-diagonal CSVs."""
    require(digest(ARCHIVE.read_bytes()) == SHA, "Unexpected USGS archive hash")
    for name, sha in OFFLINE_SHA.items():
        require(digest((DATA / name).read_bytes().replace(b"\r\n", b"\n")) == sha,
                "Unexpected offline table: " + name)
    offdiag = table("field_edi.csv")
    files = table("field_files.csv")
    records = {}
    with zipfile.ZipFile(ARCHIVE) as zf:
        require(sorted(i for i in zf.namelist() if i.lower().endswith(".edi")) ==
                sorted(r["member"] for r in files), "Archive members differ")
        for row in files:
            sid = row["id"]
            buf = zf.read(row["member"])
            require(digest(buf) == row["sha256"], sid + ": member hash")
            txt = buf.decode("latin1").replace("\r", "")

            def header(k):
                match = re.search(r"^[ \t]*"+re.escape(k)+r"[ \t]*=[ \t]*([^\n]+)", txt, re.M)
                return match[1].strip()

            def block(k):
                pat = r"^>"+re.escape(k)+r"[ \t]+[^\n]*//[ \t]*(\d+)\s*\n([^>]+)"
                [(count, string)] = re.findall(pat, txt, re.M)
                values = np.array(list(map(float, string.split())))
                require(int(count) == len(values) == int(row["nf"]), sid + " " + k)
                return values

            require(header("DATAID") == sid and header("LAT") == row["lat_dms"]
                    and header("LON") == row["lon_dms"] and header("DATUM") == "WGS84"
                    and header("UNITS") == "millivolts_per_kilometer_per_nanotesla"
                    and header("transfer_function.coordinate_system") == "geographic"
                    and header("transfer_function.sign_convention") == "+"
                    and float(header("EMPTY")) == 1.e32, sid + ": EDI header")
            freq, zrot = block("FREQ"), block("ZROT")
            require(np.all(zrot == float(row["zrot_deg"])) and np.all(np.diff(freq) < 0)
                    and np.all(freq > 0), sid + ": rotation or frequency")
            parts = []
            for suffix in ("R", "I", ".VAR"):
                parts.append(np.stack([block("Z"+c+suffix) for c in
                                       ("XX", "XY", "YX", "YY")], -1).reshape(-1, 2, 2))
            re_z, im_z, var = parts
            for c, i, j in [("xy", 0, 1), ("yx", 1, 0)]:
                ref = [[float(b[k]) for k in ("f_hz", "real", "imag", "var")]
                       for b in offdiag if b["id"] == sid and b["component"] == c]
                np.testing.assert_array_equal(ref, np.column_stack(
                    [freq, re_z[:, i, j], im_z[:, i, j], var[:, i, j]]))
            t = 1/freq
            band = (t >= .01) & (t <= 10.)
            imp = (re_z + 1j*im_z)[band]
            var = var[band]
            valid = np.all(np.isfinite(imp) & np.isfinite(var) & (abs(imp.real) < 1.e31)
                           & (abs(imp.imag) < 1.e31) & (var > 0) & (var < 1.e31), axis=(1, 2))
            amp = abs(imp[:, [0, 1], [1, 0]])
            ok = valid & np.all((amp > 0) & (var[:, [0, 1], [1, 0]] <= (QMAX*amp)**2), 1)
            records[sid] = dict(t=t[band], z=imp, var=var, valid=valid,
                                n_good=int(ok.sum()), elev_m=float(header("ELEV")),
                                lon=dms(row["lon_dms"]), lat=dms(row["lat_dms"]),
                                zrot=zrot[0], sha256=row["sha256"])
    require(len(records) == 23 and len(offdiag) == 2*sum(int(r["nf"]) for r in files),
            "Incomplete release")
    return records


def project(lonlat):
    """Geodetic WGS84 to local tangent east/north in km at the survey centroid."""
    lon, lat = np.radians(lonlat).T
    a, f = 6378.137, 1/298.257223563
    e2 = f*(2-f)
    n = a / np.sqrt(1-e2*np.sin(lat)**2)
    xyz = np.c_[n*np.cos(lat)*np.cos(lon), n*np.cos(lat)*np.sin(lon),
                n*(1-e2)*np.sin(lat)]
    l, p = lon.mean(), lat.mean()
    basis = np.array([[-np.sin(l), np.cos(l), 0.],
                      [-np.cos(l)*np.sin(p), -np.sin(l)*np.sin(p), np.cos(p)]])
    return (xyz-xyz.mean(0)) @ basis.T


def pca(en):
    r = en-en.mean(0)
    eig, u = np.linalg.eigh(r.T@r)
    direction = np.sign(u[0, -1])*u[:, -1]
    x, offset = r@direction, r@[-direction[1], direction[0]]
    return x, offset, np.degrees(np.arctan2(*direction)), eig[-1]/eig.sum()


def select(records):
    """Choose by coverage and geometry only, before any dimensionality or fit test."""
    grids = Counter(tuple(v["t"]) for v in records.values())
    grid = grids.most_common(1)[0][0]
    keep, unique = {}, {}
    audit = {}
    for sid, v in records.items():
        loc = (v["lon"], v["lat"])
        unique.setdefault(loc, len(unique))
        audit[sid] = dict(native_grid=tuple(v["t"]) == grid, good_pairs=v["n_good"],
                          available=len(v["t"]), lon=loc[0], lat=loc[1])
        if tuple(v["t"]) == grid and v["n_good"] >= .8*len(grid):
            if loc not in keep or v["n_good"] > records[keep[loc]]["n_good"]:
                keep[loc] = sid
    en = project(list(unique))
    lookup = {sid: en[unique[loc]] for loc, sid in keep.items()}
    best = None
    for n in range(min(12, len(lookup)), 7, -1):
        for group in combinations(sorted(lookup), n):
            x, offset, az, frac = pca(np.stack([lookup[i] for i in group]))
            order = x.argsort()
            gaps = np.diff(x[order])
            if gaps.min() < .20 or gaps.max() > 3.0:
                continue
            risk = np.mean(offset**2)
            if best is None or risk < best[0]:
                best = (risk, [group[i] for i in order], x[order]-x.min(),
                        offset[order], az, frac)
        if best:
            break
    require(best is not None, "No eligible native-period transect")
    mse, ids, x, offset, az, frac = best
    meta = dict(rule="Modal exact period grid in [0.01,10] s; >=80% valid full tensors "
                "with both native off-diagonal relative errors <=0.20; one per coordinate. "
                "Maximize count (8-12) with PCA spacings 0.20-3 km; tie-break by minimum "
                "RMS cross-track offset. No fit, skew, phase or resistivity cut.",
                candidate_ids=sorted(lookup), archive_audit=audit,
                n_unique_locations=len(unique), survey_azimuth_deg=pca(en)[2],
                projection="WGS84 ellipsoid, local EN tangent at mean unique lon/lat; "
                "centred PCA, positive x eastward, positive offset to left, x0 at first projection",
                pca_variance_fraction=frac, profile_azimuth_deg=az,
                strike_frame_deg=(az-90) % 180, rms_offset_km=np.sqrt(mse),
                max_abs_offset_km=max(abs(offset)), span_km=x[-1], gaps_km=np.diff(x))
    return ids, x, offset, az, meta


def rotate(z, v, theta):
    c, s = np.cos(np.radians(theta)), np.sin(np.radians(theta))
    r = np.array([[c, s], [-s, c]])
    return r@z@r.T, (r**2)@v@(r**2).T


def tensor(z):
    """Caldwell phase tensor; strike estimate is the left major axis modulo 90."""
    phi = np.linalg.solve(z.real, z.imag)
    a, b, c, d = phi[..., 0, 0], phi[..., 0, 1], phi[..., 1, 0], phi[..., 1, 1]
    beta = .5*np.degrees(np.arctan2(b-c, a+d))
    alpha = .5*np.degrees(np.arctan2(b+c, a-d))
    s = np.linalg.svd(phi, compute_uv=False)
    return phi, beta, (alpha-beta) % 90, (s[..., 0]-s[..., 1])/s.sum(-1)


def circular(az):
    z = np.mean(np.exp(4j*np.radians(az)))
    return dict(n=az.size, mean_mod90_deg=(np.angle(z, deg=True)/4) % 90,
                resultant_R4=abs(z), bins_deg=np.arange(0, 91, 10),
                counts=np.histogram(az, np.arange(0, 91, 10))[0])


def dimensionality(beta, strike, ell, mask, frame):
    b = abs(beta[mask])
    az = strike[mask]
    return dict(n=b.size, beta_abs_deg_q10_q25_q50_q75_q90=np.percentile(b, [10,25,50,75,90]),
                median_abs_beta_deg=np.median(b), max_abs_beta_deg=b.max(),
                fraction_abs_beta_gt3=np.mean(b > 3), fraction_abs_beta_gt5=np.mean(b > 5),
                strike=circular(az), median_ellipticity=np.median(ell[mask]),
                median_strike_mismatch_deg=np.median(abs((az-frame+45) % 90-45)))


def observations():
    records = source()
    ids, x, offsets, az, meta = select(records)
    t = records[ids[0]]["t"]
    z, v, valid = [np.stack([records[s][k] for s in ids], 1) for k in ("z", "var", "valid")]
    require(valid.all(), "Selected tensor has missing entries; do not rotate missing values")
    # Geographic x=N,y=E as explicitly declared by the transfer functions. Do
    # not undo a presumed processing rotation or apply declination a second time.
    theta = az-90
    zr, vr = rotate(z, v, theta)
    imp = np.stack([zr[..., 0, 1], -zr[..., 1, 0]])
    e = np.sqrt(np.stack([vr[..., 0, 1], vr[..., 1, 0]]))/abs(imp)
    mask = valid & np.all(np.isfinite(e) & (e > 0) & (e <= QMAX), 0)
    phi, beta, strike, ell = tensor(z)
    np.testing.assert_allclose(beta, tensor(zr)[1], atol=1.e-9)
    # Cross-check strike via the principal axis of Phi Phi^T, not a linear mean.
    major = np.linalg.eigh(phi@phi.swapaxes(-1, -2))[1][..., -1]
    axis = np.degrees(np.arctan2(major[..., 1], major[..., 0]))
    np.testing.assert_allclose((axis-strike+45) % 90 - 45, 0., atol=1.e-8)
    obs = np.stack([np.log(.2*t[None, :, None]*abs(imp)**2), np.angle(imp, deg=True)], -1)
    sigma = np.maximum(e[None, ..., None]*FACTOR, FLOORS[:, None, None, None, :])
    require(np.isfinite(obs).all() and np.isfinite(sigma).all() and mask.any(1).all(),
            "Nonfinite channels or empty period")
    stations = []
    for j, sid in enumerate(ids):
        r = records[sid]
        stations.append(dict(id=sid, lon=r["lon"], lat=r["lat"], elev_m=r["elev_m"],
                             x_km=x[j], offset_km=offsets[j], sha256=r["sha256"],
                             zrot_deg=r["zrot"], n_pairs=mask[:, j].sum(),
                             tensor=dimensionality(beta[:, j], strike[:, j], ell[:, j],
                                                   mask[:, j], theta)))
    meta.update(stations=stations, periods_s=t, retained_stations_per_period=mask.sum(1),
                n_pairs=mask.sum(), n_data=4*mask.sum(), n_pairs_excluded=mask.size-mask.sum(),
                excluded_pairs=[dict(station=ids[j], period_s=t[k],
                                     relative_error_te_tm=e[:, k, j])
                                for k, j in zip(*np.where(~mask))],
                relief_m=np.ptp([s["elev_m"] for s in stations]))
    pt = dict(definition="Phi=Re(Z)^(-1) Im(Z); beta=atan2(Phi12-Phi21,Phi11+Phi22)/2; "
              "strike=(atan2(Phi12+Phi21,Phi11-Phi22)/2-beta) mod 90, clockwise from N. "
              "Ellipticity=(smax-smin)/(smax+smin) from singular values; R4=|mean exp(4i strike)|.",
              all_native=dimensionality(beta, strike, ell, valid, theta),
              retained=dimensionality(beta, strike, ell, mask, theta),
              by_period=[dict(period_s=t[i], n=m.sum(), median_abs_beta_deg=np.median(abs(b[m])),
                              fraction_abs_beta_gt3=np.mean(abs(b[m]) > 3),
                              strike=circular(s[m])) for i, (m, b, s) in
                         enumerate(zip(mask, beta, strike))],
              strike_ellipticity_ge_0p1=circular(strike[mask & (ell >= .1)]),
              max_condition_real_Z=np.linalg.cond(z.real).max(),
              note="The 3 and 5 degree skew counts are descriptive, not exclusions. "
              "Near-circular tensors have unstable strike. Skew, scatter and offsets "
              "warn against assuming a single 2-D strike; they do not diagnose a unique cause.")
    arrays = dict(station_ids=np.array(ids), stations_km=x, cross_track_km=offsets,
                  lon=np.array([r["lon"] for r in stations]), lat=np.array([r["lat"] for r in stations]),
                  elev_m=np.array([r["elev_m"] for r in stations]), periods_s=t, frequency_hz=1/t,
                  profile_azimuth_deg=az, strike_frame_deg=theta % 180,
                  z_geo=z, var_geo=v, z_rotated=zr, var_rotated=vr, impedance=imp,
                  phase_tensor=phi, beta_deg=beta, strike_mod90_deg=strike, ellipticity=ell,
                  relative_error=e, mask=mask, observation=obs, sigma=sigma, floors=FLOORS)
    return arrays, meta, pt


# All lengths in km. The model itself reaches the surface. Outer cells are
# fitted too; no artificial 10 km overburden, centring or reflected stations.
DEPTHS = np.array([0., .06, .15, .28, .46, .70, 1., 1.4, 1.9, 2.55, 3.4,
                   4.5, 5.9, 7.8, 10.4, 14.])
MODES = 144


def model_edges(sites):
    knots = np.r_[np.concatenate([np.linspace(a, b, int(np.ceil((b-a)/.55)), endpoint=False)
                                  for a, b in zip(sites, sites[1:])]), sites[-1]]
    pad = np.array([.20, .72, 2., 6.])
    return np.r_[sites[0]-pad[::-1], (knots[:-1]+knots[1:])/2, sites[-1]+pad]


def subdivide(edges, counts, level):
    return np.r_[np.concatenate([np.linspace(l, r, level*int(count), endpoint=False)
                                 for l, r, count in zip(edges, edges[1:], counts)]), edges[-1]]


def difference_matrix(x, z):
    """smooth_operators.roughness on a full mesh; natural top and sides."""
    dx, dz = np.diff(x), np.diff(z)
    p = len(dx)*len(dz)
    a = np.eye(p).reshape(len(dz), len(dx), p)
    hx = np.diff(a, axis=1)*np.sqrt(2*dz[:, None]/(dx[1:]+dx[:-1]))[..., None]
    hz = np.diff(a, axis=0)*np.sqrt(2*dx/(dz[1:]+dz[:-1])[:, None])[..., None]
    bot = a[-1]*np.sqrt(2*dx/dz[-1])[:, None]
    return np.vstack([hx.reshape(-1, p), hz.reshape(-1, p), bot])


def channels(dlog):
    return np.stack([2*dlog.real, np.degrees(dlog.imag)], 1)


class ProfileEngine:
    """The two discrete forward operators and exact reciprocal derivatives."""

    def __init__(self, sites, periods, level=1, modes=MODES):
        self.sites, self.periods = sites, periods
        self.X, self.Z = model_edges(sites), DEPTHS.copy()
        self.shape = (len(self.Z)-1, len(self.X)-1)
        self.p = int(np.prod(self.shape))
        self.D = difference_matrix(self.X, self.Z)
        self.modes = n = modes*level
        length = self.X[-1]-self.X[0]
        # Shift [xmin,xmax] to [0,L]. The end conditions now describe distant
        # boundaries of the full line, not a mirror plane through the target.
        k, _, _ = so.te.base.geometry(length, n, 0.)
        grams = [so.te.base.geometry(length, n, x-self.X[0])[1] for x in self.X]
        self.grams = np.diff(grams, axis=0).reshape(self.shape[1], n*n)
        self.gram_complex = self.grams.astype(complex)
        self.k = k
        self.phi = np.cos(np.outer(sites-self.X[0], k))*np.r_[1., np.full(n-1, np.sqrt(2.))]
        self.incident = np.eye(1, n, dtype=complex).ravel()
        # Include all material interfaces, a refined surface and a fixed
        # continuation to the TM impedance boundary well below the image.
        self.x = subdivide(self.X, np.clip(np.ceil(np.diff(self.X)/.085), 4, 10), level)
        ze = np.r_[0., .004, .010, .020, .036, self.Z[1:], 20., 30., 46., 70., 105.]
        self.z = subdivide(ze, [1]*5 + [5]*(len(ze)-6), level)
        self.dx, self.dz = np.diff(self.x), np.diff(self.z)
        xx, zz = self.x[:-1]+.5*self.dx, self.z[:-1]+.5*self.dz
        ix = np.searchsorted(self.X, xx)-1
        iz = np.searchsorted(self.Z, zz)-1
        self.ids = np.where(iz[:, None] < self.shape[0], iz[:, None]*self.shape[1]+ix, -1)
        np.testing.assert_array_equal(np.unique(self.ids), np.arange(-1, self.p))
        self.W = np.stack([np.interp(sites, xx, col) for col in np.eye(len(xx))], 1)
        # The receiver's interpolation stencil cannot straddle a material jump.
        for row, q in zip(self.W, sites):
            require(np.all(ix[row > 0] == np.searchsorted(self.X, q)-1), "Receiver at edge")

    def te_period(self, t, conductivity, mats, jacobian):
        """forward_te.solve at zero fixed-cover thickness + smooth_operators adjoint.

        Y is the admittance at the current layer top. Unit incident flux gives
        (Y+K) E = e0 and q=e0-K E, including the exact modal air term.
        """
        k, phi, n = self.k, self.phi, self.modes
        a = 2j*np.pi*MU*1.e6/t
        Y = np.diag(np.sqrt(k*k+a/HOST))
        trace = []
        diagonal = np.diag_indices(n)
        for mass, h in zip(mats[::-1], np.diff(self.Z)[::-1]):
            A = a*mass
            A[diagonal] += k*k
            lam, V = np.linalg.eig(A)
            s = np.sqrt(lam)
            decay = np.exp(-h*s)
            Q, B = V*s, Y@V
            R = np.linalg.solve(Q+B, (Q-B)*decay)
            M = V+(V*decay)@R
            N = Q-(Q*decay)@R
            Y = np.linalg.solve(M.T, N.T).T
            if jacobian:
                trace.append((V, s, h, decay, R, M))
        Y[diagonal] += k
        E = np.linalg.solve(Y, self.incident)
        es, qs = phi@E, phi@(self.incident-k*E)
        y = so.obs((a/1000)*es/qs, t)
        if not jacobian:
            return y, None
        gradient = phi/es[:, None] + phi*k/qs[:, None]
        fields = np.column_stack([E, np.linalg.solve(Y.T, gradient.T)])
        blocks = []
        # Bilinear (not Hermitian) reciprocal product, integrated analytically
        # for the same four exponential terms as smooth_operators.te_period.
        for sig, (V, s, h, decay, R, M) in zip(conductivity, reversed(trace)):
            down = np.linalg.solve(M, fields)
            up = R@down
            plus, minus = s[:, None]+s, s[:, None]-s
            same = -np.expm1(-h*plus)/plus
            mixed = np.divide(decay[None, :]-decay[:, None], minus,
                              out=h*np.exp(-.5*h*plus), where=abs(h*minus) > 1.e-7)
            d, u = down[:, 0], up[:, 0]
            ld = same*d[:, None]+mixed*u[:, None]
            lu = same*u[:, None]+mixed*d[:, None]
            products = (ld*down[:, 1:].T[:, None, :] + lu*up[:, 1:].T[:, None, :])
            moments = (V@products@V.T).reshape(len(self.sites), n*n)
            blocks.append((moments@self.gram_complex.T)*(a*sig))
            fields = V@(decay[:, None]*down+up)
        return y, channels(np.hstack(blocks))

    def tm_period(self, t, rho, jacobian):
        """Original harmonic-flux operator. Include variable surface and RHS terms."""
        dx, dz, W, ids = self.dx, self.dz, self.W, self.ids
        A, rhs = so.tm.operator(self.x, self.z, t, rho)
        lu = splu(A, permc_spec="MMD_AT_PLUS_A")
        h = lu.solve(rhs)
        require(np.max(abs(A@h-rhs)) <= 1.e-8*np.max(abs(rhs)), "TM linear residual")
        h = h.reshape(ids.shape)
        norm = W@(rho[0]*(1-h[0]))
        y = so.obs(2*norm/(1000*dz[0]), t)
        if not jacobian:
            return y, None
        top = (W*rho[0]).T/norm
        adj_rhs = np.zeros((h.size, len(self.sites)), complex)
        adj_rhs[:len(dx)] = top
        adj = lu.solve(adj_rhs, trans="T").reshape(*ids.shape, len(self.sites))
        out = np.zeros((self.p, len(self.sites)), complex)
        # d log Z: explicit surface rho, plus lambda^T(dA h - db) at the top.
        surface = (top-adj[0]*rhs[:len(dx), None])*(1-h[0])[:, None]
        np.add.at(out, ids[0], surface)
        for axis, widths, face in ((1, dx, dz[:, None]), (0, dz[:, None], dx)):
            l, r = ((np.s_[:, :-1], np.s_[:, 1:]) if axis == 1
                    else (np.s_[:-1, :], np.s_[1:, :]))
            half = widths/rho
            den = half[l]+half[r]
            coefficient = (2*face*(h[l]-h[r])/den**2)[..., None]*(adj[l]-adj[r])
            for side in (l, r):
                idx = ids[side]
                keep = idx >= 0
                np.add.at(out, idx[keep], coefficient[keep]*half[side][keep, None])
        return y, channels(out.T)

    def forward(self, m, jacobian=False, indices=None, pool=None):
        model = np.exp(np.asarray(m).reshape(self.shape))
        conductivity = 1/model
        mats = (conductivity@self.grams).reshape(-1, self.modes, self.modes)
        rho = np.where(self.ids >= 0, model.ravel()[self.ids], HOST)

        def pair(index):
            t = self.periods[index]
            e, je = self.te_period(t, conductivity, mats, jacobian)
            h, jh = self.tm_period(t, rho, jacobian)
            return np.stack([e, h]), np.stack([je, jh]) if jacobian else None

        if indices is None:
            indices = range(len(self.periods))
        result = (map if pool is None else pool.map)(pair, indices)
        y, j = zip(*result)
        y = np.stack(y, axis=1)
        require(np.isfinite(y).all(), "Nonfinite response")
        return y, np.stack(j, axis=1) if jacobian else None


# Preserve relative weights within an error model but not the arbitrary common
# scale of its precision in the penalty. Reported chi^2 is NEVER rescaled.
LAMBDA = 4.
STEP_TOL = 1.e-5
MAX_STEPS = 60


def residual(y, a, error):
    mask = a["mask"]
    return ((y-a["observation"])/a["sigma"][error])[:, mask, :]


def weight_scale(a, error):
    return float(np.mean((FLOORS[1]/a["sigma"][error][:, a["mask"], :])**2))


def regularizer(d, sharp):
    return float(2*np.sum(np.hypot(d, TV_EPS)-TV_EPS) if sharp else d@d)


@dataclass
class Fit:
    m: np.ndarray
    y: np.ndarray
    jac: np.ndarray
    wrms: float
    objective: float
    trace: list
    reason: str = ""


def secant_curvature(gram, pairs):
    """Limited-memory BFGS on the data term, initialized by the current J'J.

    At very poor field fits, Gauss-Newton omits substantial residual curvature.
    Use only local positive-curvature pairs; keep the penalty out of this update.
    """
    H = gram.copy()
    for s, v in pairs:
        w = H@s
        sw, sv = s@w, s@v
        if sw > 1.e-12 and .1*sw <= sv <= 100*sw:
            H += np.outer(v, v)/sv - np.outer(w, w)/sw
    return H


def invert(engine, a, error, sharp, bounds, start, pool, max_steps=MAX_STEPS, verbose=False):
    """Damped bounded Gauss-Newton with secants and four edge-IRLS steps for L1.

    Use a fixed penalty across the free/connected/disconnected fits, not a
    discrepancy retuned to make three data fits coincide. A step is accepted
    only on actual reduction of the nonlinear, regularized objective.
    """
    D, mask = engine.D, a["mask"]
    lo, hi = bounds
    scale = weight_scale(a, error)
    sigma = a["sigma"][error][:, mask, :]*np.sqrt(scale)
    obs = a["observation"][:, mask, :]
    host = np.log(HOST)
    m = np.clip(start.m if isinstance(start, Fit) else start, lo, hi)
    if isinstance(start, Fit) and np.array_equal(m, start.m):
        y, jac = start.y, start.jac
    else:
        y, jac = engine.forward(m, True, pool=pool)
    tau, tiny, trace = 1., 0, []
    pairs = []
    q2 = D.T@D
    for step in range(max_steps+1):
        r = ((y[:, mask, :]-obs)/sigma).ravel()
        J = (jac[:, mask, :, :]/sigma[..., None]).reshape(-1, engine.p)
        d = D@(m-host)
        wrms = float(np.sqrt(scale*(r@r)/len(r)))
        obj = r@r + LAMBDA*regularizer(d, sharp)
        gram, g = J.T@J, J.T@r
        if step:
            pairs.append((m-previous_m, g-previous_g))
            pairs = pairs[-12:]
        curvature = secant_curvature(gram, pairs)
        grad = g+LAMBDA*(D.T@(d/np.hypot(d, TV_EPS) if sharp else d))
        pg = np.max(abs(m-np.clip(m-grad, lo, hi)))
        trace.append(dict(step=step, wrms=wrms, objective=obj, projected_gradient=pg))
        if verbose:
            print(f"{step:02d} {wrms:.7f} obj={obj:.5f} pg={pg:.3g} tau={tau:.3g} "
                  f"rho={np.exp(m.min()):.3g}..{np.exp(m.max()):.3g}", flush=True)
        result = Fit(m, y, jac, wrms, obj, trace)
        if pg < 1.e-5 or tiny >= 2:
            result.reason = "stationary" if pg < 1.e-5 else "stable_objective_and_wrms"
            return result
        if step == max_steps:
            result.reason = "iteration_limit"
            return result
        accepted = False
        for attempt in range(9):
            if attempt == 2:
                pairs.clear()
                curvature = gram
            H = curvature + tau*np.eye(engine.p)
            dm = np.zeros_like(m)
            for _ in range(4 if sharp else 1):
                if sharp:
                    w = 1/np.hypot(d + D@dm, TV_EPS)
                    Q = D.T@(w[:, None]*D)
                else:
                    Q = q2
                previous = dm
                dm = box_step(H+LAMBDA*Q, g+LAMBDA*(Q@(m-host)), lo-m, hi-m)
                if np.max(abs(dm-previous)) < .001:
                    break
            # Trust damping is on increments only, not in the reported penalty.
            fraction = min(1., 1.5/max(1.e-14, np.max(abs(dm))))
            u = fraction*dm
            expected = (-2*g@u-u@(curvature@u)
                        + LAMBDA*(regularizer(d, sharp)-regularizer(d+D@u, sharp)))
            trial = np.clip(m+u, lo, hi)
            if expected > 0:
                yt, jt = engine.forward(trial, True, pool=pool)
                rt = ((yt[:, mask, :]-obs)/sigma).ravel()
                actual = obj - (rt@rt + LAMBDA*regularizer(D@(trial-host), sharp))
                if actual >= 1.e-4*expected:
                    accepted = True
                    break
            tau *= 6.
        if not accepted:
            raise RuntimeError("No descending Gauss-Newton step")
        ratio = actual/expected
        trace[-1].update(damping=tau, step_fraction=fraction, rejections=attempt,
                         reduction_ratio=ratio, max_log_step=np.max(abs(u)))
        tau = max(.01, tau*(.4 if ratio > .75 else (3. if ratio < .25 else 1.)))
        new_wrms = float(np.sqrt(scale*(rt@rt)/len(rt)))
        stable = actual/obj < STEP_TOL and abs(new_wrms/wrms-1.) < STEP_TOL
        tiny = tiny+1 if stable else 0
        previous_m, previous_g = m, g
        m, y, jac = trial, yt, jt


def physical_bounds(engine):
    return tuple(np.full(engine.p, v) for v in LIMITS)


def solver_checks(engine, pool):
    """Continuum checks plus centered derivatives in shallow and deep cells."""
    ii = [0, len(engine.periods)//2, len(engine.periods)-1]
    periods = engine.periods[ii]
    half = np.full(engine.p, np.log(HOST))
    y = engine.forward(half, indices=ii, pool=pool)[0]
    half_error = np.max(abs(y-[np.log(HOST), 45.]), axis=(1, 2))
    # The homogeneous test alone does not exercise vertical matching. Compare
    # both modes for a 1-km 60 ohm m layer with an analytic input impedance.
    first = np.broadcast_to(engine.Z[:-1, None] < 1., engine.shape)
    slab = np.where(first, np.log(60.), np.log(HOST))
    p = 2j*np.pi*MU/periods
    z1, z2 = np.sqrt(p*60.), np.sqrt(p*HOST)
    f = np.tanh(1000*np.sqrt(p/60.))
    theory = so.obs(z1*(z2+z1*f)/(z1+z2*f), periods)
    y = engine.forward(slab, indices=ii, pool=pool)[0]
    slab_error = np.max(abs(y-theory[None, :, None, :]), axis=(1, 2))
    for err in (half_error, slab_error):
        require(np.all(err[0] < [1.e-7, 1.e-6]) and np.all(err[1] < [.005, .12]),
                "Continuum test failed: " + str(err))
    rng = np.random.default_rng(731)
    m = half + rng.normal(size=engine.p)*.75
    _, jac = engine.forward(m, True, ii, pool)
    direct = np.zeros(engine.shape)
    direct[0, np.searchsorted(engine.X, engine.sites)-1] = 1.
    band = np.zeros(engine.shape)
    band[7:11, engine.shape[1]//2] = 1.
    fd_errors = {}
    h = .002
    for name, v in [("random", rng.normal(size=m.size)), ("surface", direct.ravel()),
                    ("deep_column", band.ravel())]:
        plus, minus = [engine.forward(m+sign*h*v, False, ii, pool)[0] for sign in (1., -1.)]
        fd = (plus-minus)/(2*h)/FLOORS[1]
        fit = (jac@v)/FLOORS[1]
        err = np.array([np.linalg.norm(j-k)/np.linalg.norm(k) for j, k in zip(fit, fd)])
        require(np.max(err) < 5.e-4, "Derivative check failed " + name + str(err))
        fd_errors[name] = err
    return dict(periods_s=periods, order="TE, TM; continuum columns ln rho_a, phase deg",
                homogeneous_max_absolute_error=half_error, two_layer_max_absolute_error=slab_error,
                jacobian_relative_errors=fd_errors, fd_step=h, fd_limit=5.e-4)


def gate_metrics(pred, a, error):
    """Field analogue of robust.py: absolute screen, then surviving path labels.

    Also calculate the analytic single-opponent contrast for transparency. With
    regularized fits and a data-selected target this is NOT a size-controlled LR
    test. In particular, a relative advantage cannot rescue poor absolute fits.
    """
    res = np.stack([residual(y, a, error) for y in pred])
    nd = res[0].size
    ss = np.sum(res**2, axis=(1, 2, 3))
    rms = np.sqrt(ss/nd)
    cap = float(ncx2.ppf(CHI_QUANTILE, nd, EPS**2))
    ok = ss <= cap
    diff = float(ss[2]-ss[1])
    distance = float(np.linalg.norm(res[2]-res[1]))
    # For one fixed opponent robust.calibrate's analytic tail bound is
    # Phi(eps - distance/2 - threshold/distance) <= alpha.
    llr_min = max(0., distance*(ndtri(1.-ALPHA)+EPS-distance/2))
    gate1 = "pass" if ok[0] and (ok[1] or ok[2]) else "fail"
    if gate1 == "fail":
        gate2, verdict = "not_reached", "abstain_absolute_misfit"
    elif ok[1] and ok[2]:
        gate2, verdict = "mixed", "abstain_both_paths_adequate"
    elif abs(diff)/2 <= llr_min:
        gate2, verdict = "insufficient_contrast", "abstain_weak_contrast"
    else:
        gate2 = "connected_only" if ok[1] else "disconnected_only"
        verdict = "conditional_" + gate2
    out = dict(n_data=nd, chi2_limit=cap, wrms_limit=np.sqrt(cap/nd))
    for k, key in enumerate(("free", "conn", "disconn")):
        out["wrms_"+key] = rms[k]
        out["chi2_"+key] = ss[k]
        out["adequate_"+key] = bool(ok[k])
        out["wrms_te_"+key], out["wrms_tm_"+key] = np.sqrt(np.mean(res[k]**2, (1, 2)))
    out.update(delta_wrms=rms[2]-rms[1], delta_chi2=diff,
               conn_minus_free_wrms=rms[1]-rms[0], disconn_minus_free_wrms=rms[2]-rms[0],
               conn_minus_free_chi2=ss[1]-ss[0], disconn_minus_free_chi2=ss[2]-ss[0],
               path_distance_sigma=distance, analytic_lr_threshold=llr_min,
               gate1=gate1, gate2=gate2, verdict=verdict)
    return out


def per_group(y, a, error):
    """WRMS by station, native period and physical channel with the saved mask."""
    w = a["mask"]
    sigma = a["sigma"][error]
    diff = y-a["observation"]
    r = (diff/sigma)**2
    paired = r.mean((0, 3))*w
    # A secondary fixed-Earth diagnostic, never used to change a fitted datum:
    # minimize over one frequency-independent additive log-rho_a correction
    # per receiver and mode. An amplitude offset cannot fix a phase residual.
    precision = w/sigma[..., 0]**2
    offset = -np.sum(diff[..., 0]*precision, axis=1)/precision.sum(axis=1)
    amp = ((diff[..., 0]+offset[:, None, :])/sigma[..., 0])**2
    shifted = np.sqrt(np.sum((amp+r[..., 1])*w)/(4*w.sum()))
    phase_bound = np.sqrt(np.sum(r[..., 1]*w)/(4*w.sum()))
    require(phase_bound <= shifted+1.e-10 and shifted <= np.sqrt(paired.sum()/w.sum())+1.e-10,
            "Invalid fixed-model static offset check")
    return dict(station_wrms=np.sqrt(paired.sum(0)/w.sum(0)),
                period_wrms=np.sqrt(paired.sum(1)/w.sum(1)),
                channel_wrms=np.sqrt(r[:, w, :].mean(1)),
                phase_contribution_to_wrms=phase_bound,
                fixed_earth_static_check=dict(add_to_predicted_ln_rho_a=offset, wrms=shifted))


def target(engine, free):
    """Fix one image-defined local hypothesis BEFORE comparing constrained fits.

    Minimize the worse of the two same-depth flank minima in the outer thirds
    under the survey. Exclude cells centred beyond the end receivers. Put the
    gap at the largest intervening free value; allow detours within a 3-row ROI.
    This is exploratory selection, not an independent geological hypothesis.
    """
    x = (engine.X[:-1]+engine.X[1:])/2
    z = (engine.Z[:-1]+engine.Z[1:])/2
    span = engine.sites[-1]
    left = np.flatnonzero((x >= 0) & (x <= span/3))
    right = np.flatnonzero((x >= 2*span/3) & (x <= span))
    rho = np.exp(free.reshape(engine.shape))
    candidates = []
    for k in np.flatnonzero((z >= 1.) & (z <= 6.)):
        i = left[np.argmin(rho[k, left])]
        j = right[np.argmin(rho[k, right])]
        candidates.append((max(rho[k, i], rho[k, j]), k, i, j))
    _, k, i, j = min(candidates)
    b = i+1+np.argmax(rho[k, i+1:j])
    masks = {name: np.zeros(engine.shape, bool)
             for name in ("roi", "anchors", "link", "barrier")}
    masks["roi"][k-1:k+2, i:j+1] = True
    masks["anchors"][k, [i, j]] = True
    masks["link"][k, i:j+1] = True
    masks["barrier"][k-1:k+2, b] = True
    info = dict(reference="5pct, L2, free", row=k, left_col=i, right_col=j, gap_col=b,
                rule="Within 1-6 km depth (cell centres), select the row minimizing the larger "
                "of the left/right outer-third resistivity minima under the receivers; use "
                "these two cells as anchors. Barrier at maximum strictly between them. "
                "All extrema break ties by first index. Freeze for all 18 fits.",
                anchor_centres_x_km=x[[i, j]], anchor_depth_edges_km=engine.Z[k:k+2],
                anchor_rho_ohm_m=rho[k, [i, j]], gap_x_edges_km=engine.X[b:b+2],
                gap_centre_rho_ohm_m=rho[k, b], roi_x_edges_km=engine.X[[i, j+1]],
                nearest_receiver_distance_to_gap_centre_km=np.min(abs(engine.sites-x[b])),
                receivers_above_barrier=int(np.sum((engine.sites >= engine.X[b]) &
                                                    (engine.sites < engine.X[b+1]))),
                roi_depth_edges_km=engine.Z[[k-1, k+2]],
                link_cell_count=masks["link"].sum(), barrier_cell_count=masks["barrier"].sum(),
                hypothesis="Both refits require anchors <=10 ohm m. Connected: <=10 ohm m "
                "along their entire common row. Disconnected: >=100 ohm m through the "
                "three-row depth window at the gap; no other path cells fixed. "
                "All remaining cells are reoptimized, not patched after the fit.",
                interpretation="Minimum possible maximum cell rho on a 4-neighbour path in "
                "the ROI between those exact anchors. No claim about out-of-window paths "
                "or 3-D bypasses. The imposed hypotheses are sufficient, not exhaustive.")
    return masks, info


def bounds_for(engine, masks, case):
    lo, hi = physical_bounds(engine)
    if case == 1:
        hi[masks["link"].ravel()] = np.log(10.)
    elif case == 2:
        hi[masks["anchors"].ravel()] = np.log(10.)
        lo[masks["barrier"].ravel()] = np.log(100.)
    return lo, hi


def bottleneck(logrho, masks):
    rho = np.exp(logrho.reshape(masks["roi"].shape))
    levels = np.unique(rho[masks["roi"]])
    l, r = -1, len(levels)-1
    while r-l > 1:
        mid = (l+r)//2
        groups = label((rho <= levels[mid]) & masks["roi"])[0]
        a, b = groups[masks["anchors"]]
        if a == b and a != 0:
            r = mid
        else:
            l = mid
    return levels[r]


TRACE = ("step", "wrms", "objective", "projected_gradient", "damping", "step_fraction",
         "rejections", "reduction_ratio", "max_log_step")


def fit_all(engine, a, pool):
    """Three independent error models; freeze the target from the floor-5 L2 fit."""
    shape = (len(ERRORS), len(PENALTIES), len(CASES))
    models = np.zeros(shape+engine.shape)
    predicted = np.zeros(shape+a["observation"].shape)
    history = np.zeros(shape+(MAX_STEPS+1, len(TRACE)))
    status = np.empty(shape, dtype="U40")
    steps = np.zeros(shape, dtype=int)
    initial = np.full(engine.p, np.log(HOST))
    y0, j0 = engine.forward(initial, True, pool=pool)
    cold = Fit(initial, y0, j0, 0., 0., [])
    for err in (1, 2, 0):
        for reg in range(2):
            free = invert(engine, a, err, bool(reg), physical_bounds(engine),
                          smooth if reg else cold, pool)
            if not reg:
                smooth = free
            if err == 1 and reg == 0:
                masks, region = target(engine, free.m)
                print("Target x/z (km)", region["anchor_centres_x_km"],
                      region["anchor_depth_edges_km"], "flanks", region["anchor_rho_ohm_m"],
                      "intervening", round(region["gap_centre_rho_ohm_m"], 4), flush=True)
            for case in range(3):
                idx = (err, reg, case)
                fit = (invert(engine, a, err, bool(reg), bounds_for(engine, masks, case),
                              free, pool) if case else free)
                models[idx] = fit.m.reshape(engine.shape)
                predicted[idx] = fit.y
                n = len(fit.trace)
                history[idx][:n] = [[item.get(k, 0.) for k in TRACE] for item in fit.trace]
                steps[idx], status[idx] = n-1, fit.reason
                path = bottleneck(fit.m, masks)
                print(f"{ERRORS[err]:>8s} {PENALTIES[reg]:>7s} {CASES[case]:>12s} "
                      f"WRMS {fit.wrms:.9f} path {path:.3f} steps {n-1} {fit.reason}", flush=True)
    return dict(**a, x_edges_km=engine.X, z_edges_km=engine.Z, tm_x_edges_km=engine.x,
                tm_z_edges_km=engine.z, te_modes=engine.modes, error_models=np.array(ERRORS),
                regularizers=np.array(PENALTIES), hypotheses=np.array(CASES),
                mode_names=np.array(["TE", "TM"]), channels=np.array(["ln_rho_a", "phase_deg"]),
                log_rho=models, rho_ohm_m=np.exp(models), predicted=predicted,
                initial_predicted=y0, trace=history, trace_columns=np.array(TRACE),
                steps=steps, stop_reason=status, **masks)


def save_models(engine, a, pool):
    require(not any(q.exists() for q in (MODELS, CSV, SUMMARY)), "Outputs already present")
    saved = fit_all(engine, a, pool)
    with io.BytesIO() as stream:
        np.savez_compressed(stream, **saved)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as check:
            for key, value in saved.items():
                np.testing.assert_array_equal(check[key], value)
        with MODELS.open("xb") as fp:
            fp.write(stream.getvalue())


def zones(engine, log_rho):
    """Four-neighbour depressions in the free image, not interpreted geology."""
    x, z = engine.X, engine.Z
    cx, cz = (x[1:]+x[:-1])/2, (z[1:]+z[:-1])/2
    area = np.diff(z)[:, None]*np.diff(x)
    rho = np.exp(log_rho)
    under = (x[1:] > 0) & (x[:-1] < engine.sites[-1])
    active = under & (cz[:, None] >= .7) & (cz[:, None] <= 6.)
    comp, count = label(active & (rho <= 10.+1.e-10))
    result = []
    for group in range(1, count+1):
        zidx, xidx = np.where(comp == group)
        k = np.argmin(rho[zidx, xidx])
        result.append(dict(cells=len(zidx), area_km2=area[zidx, xidx].sum(),
                           extent_x_km=[x[xidx.min()], x[xidx.max()+1]],
                           extent_depth_km=[z[zidx.min()], z[zidx.max()+1]],
                           min_rho_ohm_m=rho[zidx[k], xidx[k]],
                           min_at_x_depth_km=[cx[xidx[k]], cz[zidx[k]]]))
    return sorted(result, key=lambda r: -r["area_km2"])


def check_model(engine, arrays, saved, masks, idx, pool):
    """Re-solve both field equations from log rho, not from saved predictions."""
    err, reg, case = idx
    m = saved["log_rho"][idx]
    lo, hi = bounds_for(engine, masks, case)
    require(np.all((m.ravel() >= lo-1.e-11) & (m.ravel() <= hi+1.e-11)),
            "Violation of model bounds")
    path = bottleneck(m, masks)
    if case == 1:
        require(path <= 10.+1.e-9, "Link constraint not realized")
    if case == 2:
        require(path >= 100.-1.e-9, "Gap bypass inside the ROI")
    y = engine.forward(m, pool=pool)[0]
    recorded = saved["predicted"][idx]
    err_y = np.max(abs(y-recorded))
    require(err_y < 1.e-6, "Physical-channel replay mismatch")
    r = residual(y, arrays, err)
    chi2 = float(np.sum(r*r))
    wrms = np.sqrt(chi2/r.size)
    n = int(saved["steps"][idx])
    trace = saved["trace"][idx][:n+1]
    np.testing.assert_array_equal(trace[:, 0], np.arange(n+1))
    require(np.all(np.diff(trace[:, 2]) < 0.), "Optimization trace not decreasing")
    err_wrms = abs(wrms-trace[-1, 1])
    require(err_wrms < 1.e-6, "Achieved WRMS not reproduced")
    d = engine.D@(m.ravel()-np.log(HOST))
    penalty = regularizer(d, reg)
    objective = chi2/weight_scale(arrays, err)+LAMBDA*penalty
    np.testing.assert_allclose(objective, trace[-1, 2], rtol=1.e-9, atol=1.e-7)
    details = dict(wrms=wrms, chi2=chi2, n_data=r.size, bottleneck_ohm_m=path,
                   gap_min_ohm_m=np.exp(m[masks["barrier"]]).min(),
                   link_max_ohm_m=np.exp(m[masks["link"]]).max(),
                   anchor_rho_ohm_m=np.exp(m[masks["anchors"]]),
                   rho_range_ohm_m=np.exp([m.min(), m.max()]), steps=n,
                   stop=str(saved["stop_reason"][idx]), initial_wrms=trace[0, 1],
                   regularizer=penalty, normalized_objective=objective,
                   last_relative_reduction=1-trace[-1, 2]/trace[-2, 2] if n else None,
                   wrms_last_five=trace[-5:, 1], lowest_wrms_on_accepted_trace=trace[:, 1].min(),
                   projected_gradient=trace[-1, 3], rejected_steps=trace[:, 6].sum(),
                   max_abs_replay_error=err_y, abs_wrms_replay_error=err_wrms,
                   **per_group(y, arrays, err))
    if case == 0:
        details["conductive_components"] = zones(engine, m)
    return y, details


def audit(engine, a, saved, pool, refine):
    for k, value in a.items():
        if np.issubdtype(np.asarray(value).dtype, np.number):
            np.testing.assert_allclose(saved[k], value, rtol=1.e-12, atol=1.e-11)
        else:
            np.testing.assert_array_equal(saved[k], value)
    require(saved["log_rho"].shape == (3, 2, 3)+engine.shape, "Unexpected model count")
    np.testing.assert_allclose(np.exp(saved["log_rho"]), saved["rho_ohm_m"], rtol=1.e-14)
    for key, val in (("x_edges_km", engine.X), ("z_edges_km", engine.Z),
                     ("tm_x_edges_km", engine.x), ("tm_z_edges_km", engine.z),
                     ("te_modes", engine.modes), ("regularizers", PENALTIES),
                     ("hypotheses", CASES), ("error_models", ERRORS), ("trace_columns", TRACE)):
        np.testing.assert_array_equal(saved[key], val)
    masks, region = target(engine, saved["log_rho"][1, 0, 0])
    for key, val in masks.items():
        np.testing.assert_array_equal(saved[key], val)
    rows, results = [], {}
    if refine:
        fine = ProfileEngine(engine.sites, engine.periods, level=2)
    for err, error in enumerate(ERRORS):
        results[error] = {}
        for reg, name in enumerate(PENALTIES):
            pair = (err, reg)
            fits, preds = {}, []
            for j, case in enumerate(CASES):
                y, details = check_model(engine, a, saved, masks, pair+(j,), pool)
                preds.append(y)
                fits[case] = details
            metrics = gate_metrics(preds, a, err)
            scale = weight_scale(a, err)
            row = dict(error_model=error, regularizer=name,
                       floor_ln_rho=FLOORS[err, 0], floor_phase_deg=FLOORS[err, 1],
                       lambda_raw=LAMBDA*scale, **metrics)
            for short, fit in zip(("free", "conn", "disconn"), fits.values()):
                for key in ("bottleneck_ohm_m", "steps", "stop", "abs_wrms_replay_error"):
                    row[key+"_"+short] = fit[key]
            c_tail = fits["connected"]["wrms_last_five"]
            d_tail = fits["disconnected"]["wrms_last_five"]
            interval = [d_tail.min()-c_tail.max(), d_tail.max()-c_tail.min()]
            row["delta_tail_min"], row["delta_tail_max"] = interval
            loss_gap = {k:fits[k]["normalized_objective"]-fits["free"]["normalized_objective"]
                        for k in ("connected", "disconnected")}
            row["free_objective_above_constrained"] = min(loss_gap.values()) < -1.e-7
            report = dict(metrics=metrics, fits=fits, last_five_delta_wrms_range=interval,
                          normalized_objective_minus_free=loss_gap,
                          any_accepted_iterate_adequate=any(
                              f["lowest_wrms_on_accepted_trace"] <= metrics["wrms_limit"]
                              for f in fits.values()))
            if refine:
                # Same physical image, same receivers, twice the Galerkin modes
                # and twice every FV subdivision. No refit at this resolution.
                yf = np.stack([fine.forward(m, pool=pool)[0] for m in saved["log_rho"][pair]])
                fine_metrics = gate_metrics(yf, a, err)
                standardized = ((yf-np.stack(preds))/a["sigma"][err])[:, :, a["mask"], :]
                report["refined_replay"] = dict(metrics=fine_metrics,
                    rms_change_in_sigma_by_case_mode=np.sqrt(np.mean(standardized**2, (2, 3))),
                    max_abs_change_in_sigma=np.max(abs(standardized)),
                    same_verdict=metrics["verdict"] == fine_metrics["verdict"],
                    same_delta_sign=np.sign(metrics["delta_wrms"]) == np.sign(fine_metrics["delta_wrms"]))
                for key in ("wrms_free", "wrms_conn", "wrms_disconn", "delta_wrms",
                            "delta_chi2", "verdict"):
                    row["refined_"+key] = fine_metrics[key]
            rows.append(row)
            results[error][name] = report
            print(f"{error:>8s} {name:>7s}: {row['wrms_free']:.8f} {row['wrms_conn']:.8f} "
                  f"{row['wrms_disconn']:.8f} D={row['delta_wrms']:+.8f} {row['verdict']}",
                  flush=True)
    return rows, results, region


def as_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def describe(engine, a, geo, pt, tests, results, region, csv_bytes):
    base = Path(__file__).resolve().parent
    scripts = (Path(__file__).name, "field.py", "smooth_operators.py", "smooth_sensitivity.py",
               "smooth_inversion_compare.py", "forward_te.py", "forward_tm.py",
               "pilot/mt2d_pair.py", "offgrid_forward.py", "inversion_ensemble.py", "robust.py")
    provenance = dict(
        citation="Peacock, J. R. and Pepin, J. D. (2024). Magnetotelluric and TEM Data from "
                 "the Umatilla Indian Reservation Geothermal Resources Assessment, Phase 2, "
                 "2020. USGS data release (CC0 1.0).",
        doi="https://doi.org/10.5066/P9DQJTL9", archive="data/source/edis.zip",
        archive_sha256=SHA, table_sha256_lf=OFFLINE_SHA, n_edi=23,
        raw_table_sha256={k:digest((DATA/k).read_bytes()) for k in OFFLINE_SHA},
        output_sha256={CSV.name:digest(csv_bytes), MODELS.name:digest(MODELS.read_bytes())},
        code_sha256={s:digest((base/s).read_bytes()) for s in scripts},
        python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
        pinned_environment={k:os.environ[k] for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                            "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "SOURCE_DATE_EPOCH")},
        build="python -B field_profile_demo.py", replay="python -B field_profile_demo.py --replay",
        replay_refined="python -B field_profile_demo.py --replay-refined",
        scope="Independent field responses, not synthetic means with transplanted errors. "
              "This is the same public archive used elsewhere for uncertainty profiles. "
              "It supplies neither a connectivity label nor an independent validation of risk.")
    unit = dict(
        frame="x=N, y=E for the EDI transfer functions, per their geographic metadata. ZROT "
              "345.8 deg is recorded, not applied again as declination. Measurement axes "
              "are geomagnetic; the orientation assumption is conditional on the TF metadata. "
              "Set theta=profile azimuth - 90 deg. R=[[cos,sin],[-sin,cos]] at theta, "
              "Z'=R Z R^T; x' along assumed strike and y' along the survey. The tensor "
              "axes are dispersed, so this is a documented profile frame, not an inferred "
              "unique geological strike.",
        channels="TE=Z'xy, TM=-Z'yx; positive time convention. EDI (mV/km)/nT, "
                 "rho_a=0.2*T*|Z|^2 ohm m. Fit natural ln(rho_a) and arg(Z) in degrees. "
                 "No interpolation, folding, static-shift correction, phase or skew clipping.",
        errors="Treat each EDI VAR as equal variance of real and imaginary parts, with "
               "independent entries before rotation. Rotated marginal variances are "
               "(R**2) VAR (R**2)^T, with elementwise squares. Use the diagonal working "
               "approximation, ignoring induced and site/frequency covariance. "
               "e=sqrt(VAR')/|Z'|; both modes must have 0<e<=0.20 before floors. "
               "First-order SDs max(2e, fractional rho floor) and max(180e/pi, phase floor). "
               "Reported = unfloored propagated EDI SDs, not independently verified errors.",
        per_error_model={}, paired_mask_shared=True)
    for err, name in enumerate(ERRORS):
        s = a["sigma"][err][:, a["mask"], :]
        unit["per_error_model"][name] = dict(floors=FLOORS[err],
            sd_min_median_max=np.quantile(s, [0., .5, 1.], axis=(0, 1)),
            n_channels_at_floor=np.sum(s == FLOORS[err], axis=(0, 1)),
            precision_scale=weight_scale(a, err), raw_lambda=LAMBDA*weight_scale(a, err))
    inv = dict(
        operators="Full asymmetric line, flat surface, isotropic cells. TE: exact cosine "
                  "interval Grams from forward_te.base.geometry, modal air admittance and "
                  "layer matching at zero fixed-cover thickness, reciprocal volume products. "
                  "TM: forward_tm.operator, harmonic faces, direct surface flux interpolation, "
                  "explicit variable top and RHS derivatives. No fixed-cover bias subtraction. "
                  "Both return offgrid_forward.obs. Natural sides, fixed continuation below "
                  "14 km. No synthetic mirroring/known cover, no nuisance statics or topography.",
        te_modes=engine.modes, tm_cell_shape=engine.ids.shape, grid_shape=engine.shape,
        model_parameters=engine.p, x_edges_km=engine.X, z_edges_km=engine.Z,
        fixed_halfspace_ohm_m=HOST, search_bounds_ohm_m=np.exp(LIMITS),
        objective="Minimize chi2/s + lambda*P(D (m-ln host)), m=ln rho; "
                  "s=mean((sigma_floor5/sigma)^2) on retained scalars where sigma_floor5 "
                  "is the constant (0.05,1.43) pair. This normalizes overall precision "
                  "only for the penalty. Raw chi2 and WRMS always use unscaled SDs. "
                  "D has geometry-weighted horizontal and vertical differences plus "
                  "bottom contact. P_L2=sum d^2; P_IRLS=2 sum(hypot(d,eps)-eps). "
                  "No retuning to force a discrepancy or equalize the competing fits.",
        lambda_normalized=LAMBDA, irls_epsilon=TV_EPS, irls_inner_max=4,
        algorithm="Damped bounded Gauss-Newton using exact operator derivatives, "
                  "limited-memory positive secant updates of misfit curvature and "
                  "inversion_ensemble.box_step. Start all L2 free fits at the same 100 ohm m "
                  "half-space; start free IRLS from corresponding free L2. Start each "
                  "constrained fit from the clipped free image of the same penalty. "
                  "Only accept actual nonlinear objective descent; maximum log step 1.5.",
        stop="Two successive relative changes of both regularized objective and WRMS below "
             "tolerance, projected gradient <1e-5, or flagged iteration cap. Achieved "
             "local fits, not certified global minima or profile likelihood bounds.",
        relative_tolerance=STEP_TOL, max_steps=MAX_STEPS,
        tail_check="Cross-range of disconnected minus connected WRMS over the last five "
                   "accepted iterates of each fit, not a statistical confidence interval.",
        comparison_note="A restricted fit may lower the data-only misfit by changing roughness. "
                        "If it also lowers the full objective, the free solver did not find "
                        "the best known feasible point. Flag this local-solution effect; "
                        "neither sign nor magnitude of the contrast establishes a path.",
        static_check="Supplement only: at each fixed Earth, analytically minimize weighted "
                     "amplitude residuals over one constant additive ln rho_a offset per mode "
                     "and station. The phase contribution sqrt(chi2_phase/Nd) is a lower bound "
                     "even if amplitudes were matched exactly, for these fixed predictions. "
                     "Not a distortion inversion; no offsets enter fits, saved predictions or gates.",
        zone_definition="Four-neighbour free cells <=10 ohm m with centres 0.7-6 km deep "
                        "and columns intersecting the survey span. Image features only.",
        refined_check="Double TE modes and every TM mesh subdivision at fixed model; "
                      "recompute all 18 fits' predictions and contrasts, not a refit.")
    gates = dict(
        metrics="chi2=sum squared standardized residuals (no penalty); WRMS=sqrt(chi2/Nd); "
                "Nd is the scalar count, not residual degrees of freedom. All deltas are "
                "disconnected minus connected unless explicitly relative to free.",
        gate1="Use robust.py's absolute residual screen with the actual Nd: q=ncx2.ppf("
              "0.999,Nd,0.10^2). Require free and at least one constrained fit <=q. "
              "Absolute failure vetoes relative preference.",
        gate2="Only after Gate 1: if both paths adequate, abstain (mixed). Otherwise require "
              "|delta chi2|/2 > max(0,d*(Phi^-1(1-alpha)+eps-d/2)), d=Euclidean whitened "
              "distance between path predictions. This is the single-opponent analytic "
              "contrast of robust.py. Retain only a sole adequate, separated path.",
        reference_quantile=CHI_QUANTILE, epsilon=EPS, alpha=ALPHA,
        caveat="This transfers the two-gate logic, NOT a frozen synthetic classifier or "
               "its calibration. Fitting, selecting the interval on these data, regularization, "
               "correlation and dimensionality error preclude an exact null law, nominal "
               "coverage or geological decision. Delta chi2 has no assumed Wilks law.")
    all_reports = [v for g in results.values() for v in g.values()]
    fits = [f for d in all_reports for f in d["fits"].values()]
    tests.update(n_replayed=len(fits), wrms_tolerance=1.e-6,
                 max_abs_wrms_error=max(v["abs_wrms_replay_error"] for v in fits),
                 max_abs_response_error=max(v["max_abs_replay_error"] for v in fits),
                 n_iteration_limit=sum(v["stop"] == "iteration_limit" for v in fits),
                 refined_verdict_agreement_count=sum(v["refined_replay"]["same_verdict"]
                                                      for v in all_reports),
                 refined_delta_sign_agreement_count=sum(v["refined_replay"]["same_delta_sign"]
                                                         for v in all_reports))
    verdicts = sorted({d["metrics"]["verdict"] for d in all_reports})
    axes = dict(log_rho="error, regularizer, hypothesis, depth, profile x; natural log ohm m",
                observation="mode, period, station, channel (ln rho_a, phase deg)",
                predicted="error, regularizer, hypothesis, mode, period, station, channel",
                sigma="error, mode, period, station, channel",
                mask="period, station; True means both modes and both channels used",
                z_geo="period, station, electric axis, magnetic axis; complex EDI units",
                phase_tensor="period, station, 2, 2; angles stored separately in degrees",
                trace="error, regularizer, hypothesis, step, trace_columns; rows 0..steps "
                      "inclusive, zero padding, last row has no outgoing step",
                labels=dict(error=ERRORS, regularizer=PENALTIES, hypothesis=CASES, mode=["TE","TM"]))
    return dict(study="USGS Umatilla observed-profile decidability demonstration",
                verdicts=verdicts, provenance=provenance, profile=geo,
                phase_tensor_diagnostics=pt, observation_model=unit, inversion=inv,
                target=region, decision_rule=gates, results=results, checks=tests, npz_axes=axes)


def compare_records(rows, csv_bytes, summary, full):
    """Match CSV, JSON and the fresh forward solves; never trust a stored score."""
    tab = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf8"))))
    require(len(tab) == len(rows) == 6, "Incomplete comparison table")
    delta = 0.
    for row, old in zip(rows, tab):
        for key, val in row.items():
            if isinstance(val, (str, bool, np.bool_)):
                require(old[key] == str(val), "CSV differs: "+key)
            else:
                require(np.isclose(float(old[key]), val, rtol=1.e-9, atol=1.e-7),
                        "CSV numerical mismatch: "+key)
        group = summary["results"][row["error_model"]][row["regularizer"]]
        for case, short in zip(CASES, ("free", "conn", "disconn")):
            for metric in ("wrms", "chi2"):
                key = metric+"_"+short
                current = row[key]
                for ref in (group["metrics"][key], group["fits"][case][metric], float(old[key])):
                    if metric == "wrms":
                        delta = max(delta, abs(current-ref))
                    require(np.isclose(ref, current, rtol=1.e-9, atol=1.e-7), "JSON mismatch")
        require(group["metrics"]["verdict"] == row["verdict"], "Decision mismatch")
        if full:
            fine = group["refined_replay"]["metrics"]
            require(fine["verdict"] == row["refined_verdict"], "Refined decision mismatch")
            for key in ("wrms_free", "wrms_conn", "wrms_disconn", "delta_wrms", "delta_chi2"):
                require(np.isclose(fine[key], row["refined_"+key], rtol=1.e-9, atol=1.e-7),
                        "Refined numerical mismatch")
    require(delta < 1.e-6, "Reported WRMS not reproduced")
    return delta


def verify_and_report(engine, a, geo, pt, tests, pool, replay, replay_refined):
    existing = CSV.is_file() and SUMMARY.is_file()
    if replay or replay_refined:
        require(existing, "Missing CSV or JSON for read-only replay")
    require(CSV.exists() == SUMMARY.exists(), "Incomplete reports: will not overwrite")
    with np.load(MODELS, allow_pickle=False) as npz:
        saved = {k:npz[k] for k in npz.files}
    refine = replay_refined or not existing
    rows, results, region = audit(engine, a, saved, pool, refine=refine)
    if not existing:
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        tab = buf.getvalue().encode("utf8")
        summary = describe(engine, a, geo, pt, tests, results, region, tab)
        blob = (json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False,
                           default=as_json)+"\n").encode("utf8")
        compare_records(rows, tab, json.loads(blob), full=True)
        with CSV.open("xb") as fp:
            fp.write(tab)
        with SUMMARY.open("xb") as fp:
            fp.write(blob)
    # Every path is reopened, including both text artifacts after serialization.
    summary = json.loads(SUMMARY.read_bytes())
    for path in (CSV, MODELS):
        require(digest(path.read_bytes()) == summary["provenance"]["output_sha256"][path.name],
                "Output checksum mismatch: "+path.name)
    delta = compare_records(rows, CSV.read_bytes(), summary, full=refine)
    worst = max(f["abs_wrms_replay_error"] for g in results.values() for r in g.values()
                for f in r["fits"].values())
    print(f"PASS: 18 model replays; max |WRMS error|={max(delta, worst):.3g}; "
          "CSV/JSON/NPZ consistent.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Solver and archive checks only")
    mode.add_argument("--solve", action="store_true", help="Stage 1 only: create the model NPZ")
    mode.add_argument("--replay", action="store_true", help="Read-only replay of every saved fit")
    mode.add_argument("--replay-refined", action="store_true",
                      help="Read-only replay of both original and doubled meshes")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=5,
                        help="Independent period tasks; each BLAS/OpenMP kernel is single-threaded")
    args = parser.parse_args()
    a, geo, pt = observations()
    engine = ProfileEngine(a["stations_km"], a["periods_s"])
    print(f"{len(engine.sites)} sites, {len(engine.periods)} native periods, "
          f"{geo['n_data']} scalars, median |beta|={pt['retained']['median_abs_beta_deg']:.4f} deg",
          flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        checks = solver_checks(engine, pool)
        print("Solver checks passed; max derivative relative error",
              max(np.max(v) for v in checks["jacobian_relative_errors"].values()), flush=True)
        if args.check:
            return
        if args.solve or (not MODELS.exists() and not (args.replay or args.replay_refined)):
            save_models(engine, a, pool)
            if args.solve:
                return
        verify_and_report(engine, a, geo, pt, checks, pool, args.replay, args.replay_refined)


if __name__ == "__main__":
    main()
