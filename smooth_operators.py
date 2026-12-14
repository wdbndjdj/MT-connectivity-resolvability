"""Exact discrete TE and TM sensitivities for a symmetric 2-D MT image.

Lengths in km, resistivity in ohm m. The image consists of independent
log-resistivities on one side of the symmetry plane; it is NOT interpolated
from the catalogue. The original operators supply all predicted observations.
The Jacobian acts on log resistivity. Complex transposes in this module are
bilinear (not Hermitian), before taking the real and imaginary parts of d ln Z.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'

from functools import lru_cache
import numpy as np
from scipy.sparse.linalg import splu
from design import stations, periods
import forward_te as te
import forward_tm as tm
from offgrid_forward import bias, obs

# The free domain extends beyond both sides and below the anomaly. The central
# column is 250 m wide on the half mesh; a 500 m seam is representable.
X = np.r_[0., .25, .5, .75, np.arange(1., 8.01, .5), 9., 10., 11., 12.]
Z = np.r_[np.arange(10., 15.01, .5), 16., 17., 18.5, 20.]
SHAPE = (len(Z)-1, len(X)-1)
P = int(np.prod(SHAPE))
SCALE = np.array([.05, 1.5])
POS = stations[stations > 0.]
MIRROR = np.searchsorted(POS, abs(stations))


def roughness():
    """Finite-volume integral of |grad m|^2 plus contact with the fixed host.

    Homogeneous Neumann at x=0; no smoothing across the known cover interface.
    Right and bottom faces couple to the 300 ohm m half-space. Distances are
    measured centre to centre, or centre to fixed boundary.
    """
    dx, dz = np.diff(X), np.diff(Z)
    a = np.eye(P).reshape(*SHAPE, P)
    hx = np.diff(a, axis=1)*np.sqrt(2*dz[:, None]/(dx[1:]+dx[:-1]))[..., None]
    hz = np.diff(a, axis=0)*np.sqrt(2*dx/(dz[1:]+dz[:-1])[:, None])[..., None]
    side = a[:, -1]*np.sqrt(2*dz/dx[-1])[:, None]
    bottom = a[-1]*np.sqrt(2*dx/dz[-1])[:, None]
    return np.vstack((hx.reshape(-1, P), hz.reshape(-1, P), side, bottom))


def layers(log_rho):
    rho = np.exp(log_rho).reshape(SHAPE)
    return tuple((tuple(zip(X[:-1], X[1:], row)), dz)
                 for row, dz in zip(rho, np.diff(Z)))


def channels(dlog):
    # d ln rho_a = 2 Re(d ln Z), d phi = (180/pi) Im(d ln Z).
    return np.stack([2*dlog.real, np.degrees(dlog.imag)], axis=1)[MIRROR]


def te_period(T, cover, stack, jacobian, modes=192):
    """Reciprocal-field derivative of the Galerkin admittance.

    With Y the top Dirichlet-to-Neumann map and P(z) the field propagator,
    dY = integral P^T dA P dz. Here dA/dm_k = -a exp(-m_k) Gram_k.
    Multiplying incident and reciprocal fields gives four exponential products;
    these are integrated analytically in each layer, including the equal-root
    limit. No numerical differentiation of eigenvectors is needed.
    """
    blocks = []

    def derivative(layers, trace, system, field, gradient, a, gram):
        adj = np.linalg.solve(system.T, gradient[stations > 0.].T)
        fields = np.column_stack([field, adj])
        weights = np.stack([gram(b)-gram(l) for l, b in zip(X[:-1], X[1:])])
        weights = weights.reshape(len(X)-1, -1)
        for k, (mat, h) in enumerate(layers):
            V, s, decay, R, M = trace[layers[k:]]
            down = np.linalg.solve(M, fields)
            up = R@down
            plus = s[:, None]+s
            minus = s[:, None]-s
            same = -np.expm1(-h*plus)/plus
            # Use a divided difference away from equality, midpoint limit near it.
            mixed = np.divide(decay[None, :]-decay[:, None], minus,
                              out=h*np.exp(-.5*h*plus), where=abs(h*minus)>1.e-7)
            d, u = down[:, 0], up[:, 0]
            ld = same*d[:, None]+mixed*u[:, None]
            lu = same*u[:, None]+mixed*d[:, None]
            products = ld[None]*down[:, 1:].T[:, None, :]+lu[None]*up[:, 1:].T[:, None, :]
            moments = (V@products@V.T).reshape(len(POS), -1)
            blocks.append((moments@weights.T)*(a/np.array([r for _, _, r in mat])))
            fields = V@(decay[:, None]*down+up)

    y = te.solve(T, 96., modes, [0], cover=cover, rectangles=[stack],
                 linearize=derivative if jacobian else None)[0]
    return y, channels(np.hstack(blocks)) if jacobian else None


@lru_cache(None)
def mesh(level):
    # Insert image boundaries into the exact catalogue FV mesh. No partial
    # averaging of a seam or snapping of the image edges to nearby cells.
    x, z = tm.mesh(level)
    x, z = np.union1d(x, X), np.union1d(z, Z)
    dx, dz = np.diff(x), np.diff(z)
    xx, zz = x[:-1]+dx/2, z[:-1]+dz/2
    ix, iz = np.searchsorted(X, xx)-1, np.searchsorted(Z, zz)-1
    ids = np.where((iz[:, None] >= 0) & (iz[:, None] < SHAPE[0]) & (ix < SHAPE[1]),
                   iz[:, None]*SHAPE[1]+ix, -1)
    assert np.array_equal(np.unique(ids), np.arange(-1, P))
    W = np.stack([np.interp(POS, xx, v) for v in np.eye(len(dx))], axis=1)
    return x, z, ids, W


def tm_period(T, cover, log_rho, jacobian, level=1):
    """Differentiate the exact harmonic face fluxes in forward_tm.operator."""
    x, z, ids, W = mesh(level)
    dx, dz = np.diff(x), np.diff(z)
    rho = np.where(z[:-1, None] < 10., cover, np.where(ids >= 0, np.exp(log_rho)[ids], 300.))
    A, b = tm.operator(x, z, T, rho)
    lu = splu(A, permc_spec='MMD_AT_PLUS_A')
    h = lu.solve(b)
    assert np.max(abs(A@h-b))/np.max(abs(b)) < 1.e-8
    norm = 1.-W@h[:len(dx)]
    zz = 2*cover*norm/(1000*dz[0])
    y = (obs(zz, T)-bias(z, T, cover))[MIRROR]
    if not jacobian:
        return y, None
    # d ln Z = W A^{-1} (dA) h / (1-W h); the cover and bias are fixed here.
    rhs = np.zeros((len(h), len(POS)), complex)
    rhs[:len(dx)] = W.T/norm
    adj = lu.solve(rhs, trans='T').reshape(*ids.shape, len(POS))
    h = h.reshape(ids.shape)
    out = np.zeros((P, len(POS)), complex)
    for axis, widths, face in ((1, dx, dz[:, None]), (0, dz[:, None], dx)):
        a, b = ((np.s_[:, :-1], np.s_[:, 1:]) if axis == 1
                else (np.s_[:-1, :], np.s_[1:, :]))
        half = widths/rho
        den = half[a]+half[b]
        coefficient = (2*face*(h[a]-h[b])/den**2)[..., None]*(adj[a]-adj[b])
        for side in (a, b):
            ii = ids[side]
            keep = ii >= 0
            np.add.at(out, ii[keep], coefficient[keep]*half[side][keep, None])
    return y, channels(out.T)


def task(arg):
    t, cover, m, derivative, level = arg
    T = periods[t]
    e, je = te_period(T, cover, layers(m), derivative, 192*level)
    h, jh = tm_period(T, cover, m, derivative, level)
    return t, np.stack([e, h]), np.stack([je, jh]) if derivative else None


def forward(m, cover, pool=None, jacobian=False, level=1, indices=range(17)):
    """Return physical data and the physical-channel Jacobian (last axis)."""
    assert np.shape(m) == (P,) and np.isfinite(m).all()
    jobs = [(t, cover, m, jacobian, level) for t in reversed(indices)]
    results = sorted((pool.map if pool is not None else map)(task, jobs), key=lambda r:r[0])
    _, y, j = zip(*results)
    return np.stack(y, axis=1), np.stack(j, axis=1) if jacobian else None
