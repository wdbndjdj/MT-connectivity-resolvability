"""独立的二维 TM 有限体积计算。仅需 NumPy 和 SciPy，输出 tm_fv.csv。"""
import csv
import os
from pathlib import Path
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

MU = 4e-7 * np.pi
X = np.arange(1., 12., 2.)
SIG = np.array([.05, 1.5])
PERIODS = 10. ** (np.arange(-12, 5) / 4)
SELECT = PERIODS[[12, 14, 15, 16]]


def mesh(m, L, B):
    """非均匀网格，物性突变处为单元面，尖角附近加密。长度均为 km。"""
    def segment(a, b, n):
        u = np.arange(n*m)/(n*m)
        return a + (b-a) * u*u*(3-2*u)

    def tail(a, b):
        # 随边界外推保留内部网格，末尾单元过短时合并。
        x = a + .35*np.expm1(np.arange(0, 10*m*8)/(8*m))
        x = x[x < b]
        if b-x[-1] < .4*(x[-1]-x[-2]):
            x = x[:-1]
        return np.r_[x, b]

    x = np.r_[segment(0, 1, 8), segment(1, 6, 24), segment(6, 7, 8), tail(7, L)]
    # 近地表几何加密，兼顾最短周期 0.001 s。
    top = .05*np.expm1(np.arange(32*m)*np.log(61)/(32*m))
    u = np.arange(36*m)/(36*m)
    z = np.r_[top, 3+7*u*(2-u), segment(10, 11, 8), segment(11, 14, 20),
              segment(14, 15, 8), tail(15, B)]
    return x, z


def material(x, z, name):
    xc, zc = (x[:-1]+x[1:])/2, ((z[:-1]+z[1:])/2)[:, None]
    conn = ((name == "floor") & (zc > 14)) | ((name == "roof") & (zc < 11))
    band = np.where(conn, xc < 6, (xc > 1) & (xc < 7))
    conductor = band & (zc > 10) & (zc < 15)
    rho = np.where(zc < 10, 100., np.where(conductor, 1., 300.))
    if name in ("background", "layer"):
        rho[:] = np.where(zc < 10, 100., np.where((zc < 15) & (name == "layer"), 1., 300.))
    else:
        assert abs(np.diff(z) @ conductor @ np.diff(x) - 30.) < 1e-10
    return rho


def solve(x, z, name, T):
    """单元中心两点通量，各内边仅组装一次，底部使用垂直衰减阻抗。"""
    rho = material(x, z, name)
    dx, dz = np.diff(x), np.diff(z)[:, None]
    nx = dx.size
    a = 2j*np.pi*MU*1e6/T
    gx = 2*dz / (dx[:-1]/rho[:, :-1] + dx[1:]/rho[:, 1:])
    gz = 2*dx / (dz[:-1]/rho[:-1] + dz[1:]/rho[1:])
    diag = a * (dx*dz)
    diag[:, :-1] += gx
    diag[:, 1:] += gx
    diag[:-1] += gz
    diag[1:] += gz
    rhs = np.zeros_like(diag)
    rhs[0] = 2*dx*rho[0]/dz[0]
    diag[0] += rhs[0]
    diag[-1] += dx / (dz[-1]/(2*rho[-1]) + 1/np.sqrt(a*rho[-1]))
    hx, hz = -np.pad(gx, ((0, 0), (0, 1))).ravel()[:-1], -gz.ravel()
    A = diags((hz, hx, diag.ravel(), hx, hz), (-nx, -1, 0, 1, nx), format="csc")
    h = spsolve(A, rhs.ravel(), permc_spec="MMD_AT_PLUS_A", use_umfpack=False)
    res = np.max(abs(A @ h - rhs.ravel()))/np.max(abs(rhs))
    assert res < 1e-10
    flux = 2*rho[0]*(1-h[:nx])/dz[0]
    Z = np.interp(X, x[:-1]+dx/2, flux)/1000
    return np.column_stack((np.log(abs(Z)**2/abs(a*1e-6)), np.angle(Z, deg=True))), res


def reference(name, T):
    """一维解析层状解，SI 单位。"""
    a = 2j*np.pi*MU/T
    Z = np.sqrt(a*300.)
    for rho, t in [(1. if name == "layer" else 300., 5000.), (100., 10000.)]:
        q = np.sqrt(a*rho)
        v = np.tanh(t * np.sqrt(a/rho))
        Z = q*(Z+q*v)/(q+Z*v)
    return np.array([np.log(abs(Z)**2/abs(a)), np.angle(Z, deg=True)])


def distance(v, both=False):
    """半域白化差数组 (T,x,通道)，镜像后按 12 站的协方差计算。"""
    if not both:
        return np.sqrt(2*np.sum(v**2))
    nt, nx, _ = v.shape
    nx *= 2
    y = np.concatenate([v[:, ::-1], v], axis=1).reshape(-1, 2)
    c = np.kron(np.eye(nt), .75*np.eye(nx) + .25*np.ones((nx, nx)))
    static = 16*np.kron(np.ones((nt, nt)), np.eye(nx))
    return np.sqrt(y[:, 0] @ np.linalg.solve(c+static, y[:, 0]) +
                   y[:, 1] @ np.linalg.solve(c, y[:, 1]))


def run(m, L, B, periods):
    x, z = mesh(m, L, B)
    rows, contrasts = [], []
    # 狭长二维网格做一维基准，使用同一组深度层。
    for T in periods:
        err1 = max(np.max(abs((solve(np.arange(0., 15., 2.), z, k, T)[0]-reference(k, T))/SIG))
                   for k in ("layer", "background"))
        a, r0 = solve(x, z, "open", T)
        b, r1 = solve(x, z, "floor", T)
        c, r2 = solve(x, z, "roof", T)
        v = np.array([(b-a)/SIG, (c-a)/SIG])
        contrasts.append(v)
        d, d_roof = [distance(u) for u in v]
        for j, station in enumerate(X):
            rows.append(dict(m=m, L_km=L, B_km=B, nx=x.size-1, nz=z.size-1, T_s=T,
                             x_km=station, open_lnrho=a[j, 0], open_phase_deg=a[j, 1],
                             floor_lnrho=b[j, 0], floor_phase_deg=b[j, 1],
                             delta_lnrho=b[j, 0]-a[j, 0], delta_phase_deg=b[j, 1]-a[j, 1],
                             d_12_single_period=d, roof_lnrho=c[j, 0], roof_phase_deg=c[j, 1],
                             roof_d_12_single_period=d_roof,
                             max_res=max(r0, r1, r2), max_1d_sigma=err1))
    v, u = np.array(contrasts).transpose(1, 0, 2, 3)
    print(f"{m=} {L=} {B=} {x.size-1}x{z.size-1} nT={len(v)}",
          "floor,roof=", distance(v), distance(u),
          "single=", np.sqrt(2*np.sum(v**2, axis=(1,2))),
          "1D=", max(r['max_1d_sigma'] for r in rows), flush=True)
    if len(v) == 17:
        for cut in (13, 15, 17):
            print("cut", cut, "floor,roof iid & both",
                  [float(distance(q[:cut], mode)) for mode in (False, True) for q in (v, u)])
    return rows, v


def main():
    start = perf_counter()
    rows, vectors = [], {}
    for m, L, B, periods in [(1,144,144,PERIODS), (2,144,144,PERIODS),
                              (2,96,144,SELECT), (2,144,96,SELECT), (4,144,144,PERIODS)]:
        data, vectors[m,L,B] = run(m, L, B, periods)
        rows.extend(data)
        print(f"{perf_counter()-start:.2f} s", flush=True)
    for m in (1, 2):
        ref = vectors[m*2,144,144]
        print("mesh", m, "relative change", distance(vectors[m,144,144]-ref)/distance(ref))
    ref = vectors[2,144,144][[12,14,15,16]]
    for L, B in [(96,144), (144,96)]:
        print("boundary", L, B, "relative change", distance(vectors[2,L,B]-ref)/distance(ref))
    with Path(__file__).with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
