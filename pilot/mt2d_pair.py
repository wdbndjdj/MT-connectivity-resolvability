"""有限宽导体的二维 MT (TE) 二点试算。Python 3.9+ 和 NumPy。

在脚本目录运行 python -B mt2d_pair.py，写入同目录 mt2d_pair.csv。
详见 ../notes/mt2d.md。长度用 km，阻抗用 Ω，电导率用 S/m。
"""
import csv
from functools import lru_cache
import math
import os
from pathlib import Path
from statistics import NormalDist
import time

# 许多中等规模的复矩阵分解，避免多线程启动成本。
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

MU = math.pi * 4e-7
RHO = (1.0, 4.0)
SCALES = np.array([0.05, 1.5])   # ln rho_a 和相位角（度）的标准差
STATIONS = np.arange(-11, 12, 2, dtype=float)
PERIODS = 10.0 ** (np.arange(-12, 5) / 4)
CUTS = [12, 13, 14, 15, 16, 17]  # 周期数，前 16 个周期删去末 4 个即 12
MASKS = {
    "all": np.ones(len(STATIONS), dtype=bool),
    "omit_center": abs(STATIONS) > 1,
    "omit_outer": abs(STATIONS) < 11,
    "inner6": abs(STATIONS) <= 5,
    "outer6": abs(STATIONS) >= 7,
    "single_1km": STATIONS == 1,
}
ALPHA = 0.10
NORMAL = NormalDist()
Q = NORMAL.inv_cdf(1 - ALPHA)
GAP = abs(5000 / RHO[0] - 5000 / RHO[1])


@lru_cache(maxsize=12)
def geometry(L, n, w):
    """半域 [0,L]，保留 n 个正交余弦基。w 为导体半宽度。"""
    assert 0 <= w <= L and L >= max(abs(STATIONS))
    m = np.arange(n)
    k = math.pi * m / L
    c = np.full(n, math.sqrt(2.0))
    c[0] = 1.0
    # 在 [0,w] 上精确积分 phi_i phi_j / L，避免边界像素化。
    frac = w / L
    gram = 0.5 * frac * c[:, None] * c * (
        np.sinc(frac * (m[:, None] - m)) + np.sinc(frac * (m[:, None] + m)))
    phi = c * np.cos(STATIONS[:, None] * k)
    return k, gram, phi


def response(T, rho, L, n, w):
    """按层匹配 E_y 和 q=-dE_y/dz。空气与底部半空间解析消去。"""
    k, gram, phi = geometry(L, n, w)
    a = 1j * (2 * math.pi * MU * 1e6 / T)
    p = np.sqrt(k ** 2 + a / 100)
    b = np.sqrt(k ** 2 + a / 300)
    # 中层的 Galerkin 方程 E''=A E，衰减支 Re sqrt(lambda)>0。
    A = np.diag(b ** 2) + a * (1 / rho - 1 / 300) * gram
    lam, V = np.linalg.eig(A)
    s = np.sqrt(lam)
    t = np.exp(-5 * s)
    vs = V * s
    bv = b[:, None] * V
    # 中层底面上行振幅 v=R u，u 为中层顶面的下行振幅。
    R = np.linalg.solve(vs + bv, (vs - bv) * t)
    M = V + (V * t) @ R
    N = vs - (vs * t) @ R
    # 地表 q + k E = p0 e0。上层的上行波从 z=10 传回地表。
    d = np.exp(-10 * p)
    r = (p - k) / (p + k)
    g = 1 + r * d ** 2
    h = 1 - r * d ** 2
    f = np.zeros(n, dtype=complex)
    f[0] = d[0]
    u = np.linalg.solve(N + (p * h / g)[:, None] * M, 2 * p * f / g)
    up = (M @ u - f) / g
    surface = (1 + r) * d * up
    surface[0] += 1
    deriv = -k * surface
    deriv[0] = p[0]
    Z = (a / 1000) * (phi @ surface) / (phi @ deriv)
    return np.column_stack((np.log(abs(Z) ** 2 / abs(a * 1e-6)), np.angle(Z, deg=True)))


def layered_test():
    """同一几何取满宽，和独立一维递推比较全部周期，两种电阻率。"""
    from mt_pair import forward
    err = max(float(np.max(abs((response(T, rho, 48, 16, 48) -
                                np.array(forward(T, rho))) / SCALES)))
              for T in PERIODS for rho in RHO)
    print(f"layered max channel error / sigma = {err:.3g}", flush=True)
    assert err < 1e-9
    return err


def born_test():
    """有限宽弱扰动，独立 Green 恒等式检查非零波数的振幅和地表阻抗。"""
    L, n, w = 48, 96, 6
    k, _, phi = geometry(L, n, w)
    # 精确的矩形指示函数余弦系数。
    m = np.arange(n)
    coeff = np.sqrt(2.) * w/L * np.sinc(m * w/L)
    coeff[0] = w/L
    errors = []
    for T in (1., math.sqrt(10.), 10.):
        a = 1j * 2 * math.pi * MU * 1e6 / T
        p, b = (np.sqrt(k*k + a/rho) for rho in (100, 300))
        # 背景从 z=10 km 起全为 300 Ωm。h_k(10)=1, h'_k(10)=-b_k。
        D = (p + k*b/p)*np.sinh(10*p) + (b+k)*np.cosh(10*p)
        E10 = p[0]/D[0]
        E0 = E10 * (np.cosh(10*p[0]) + b[0]/p[0]*np.sinh(10*p[0]))
        integral = -np.expm1(-5*(b+b[0])) / (b+b[0])
        delta_E = -a * coeff * E10 * integral / D
        delta_lnZ = phi @ (delta_E * (1/E0 + k/p[0]))
        exact = np.column_stack([2*delta_lnZ.real, np.degrees(delta_lnZ.imag)])
        eps = 1.e-6
        plus, minus = (response(T, 1 / (1/300 + sign*eps), L, n, w) for sign in (1, -1))
        approx = (plus - minus) / (2*eps)
        errors.append(np.linalg.norm((exact - approx)/SCALES) / np.linalg.norm(exact/SCALES))
    print(f"Born test, max relative derivative error = {max(errors):.3g}", flush=True)
    assert max(errors) < 1.e-6
    return max(errors)


def solve(L, n, w):
    z = np.array([[response(T, rho, L, n, w) for T in PERIODS] for rho in RHO])
    assert np.isfinite(z).all()
    assert np.max(abs(z - z[:, :, ::-1])) < 1e-10
    assert np.max(abs(z[..., 1])) < 90
    return z / SCALES


def bound(d):
    """等先验、共同已知协方差，90% 平均覆盖。"""
    return GAP * max(0, NORMAL.cdf(Q - d) - ALPHA)


NOISE = {
    "iid": (0.0, 0.0),
    "common25": (0.25, 0.0),
    "shift20": (0.0, 0.20),
    "both": (0.25, 0.20),
}


def plans():
    for cut in CUTS:
        for name, keep in MASKS.items():
            yield name, (np.arange(len(PERIODS))[:, None] < cut) & keep
    # 同样补十个站×周期。基线是外侧十站，最长 1.778 s。
    keep = (np.arange(len(PERIODS))[:, None] < 14) & MASKS["omit_center"]
    keep[9:14, abs(STATIONS) == 1] = True
    assert keep.sum() == 150
    yield "restore_center5", keep


def whiten(z, keep, noise):
    """先选出实际观测，再对白化协方差做 Cholesky。"""
    gamma, tau = NOISE[noise]
    T, X = np.nonzero(keep)
    y = z[:, keep, :].copy()
    if gamma or tau:
        common = (1 - gamma) * np.eye(len(T)) + gamma * (T[:, None] == T)
        for ch in (0, 1):
            cov = common
            if ch == 0:
                cov = common + (tau / SCALES[0]) ** 2 * (X[:, None] == X)
            y[:, :, ch] = np.linalg.solve(np.linalg.cholesky(cov), y[:, :, ch].T).T
    return y


def common_components(z, keep):
    """矩形测网且静态位移为零，分解各周期各通道的跨站均值和站间偏差。"""
    if not np.array_equal(keep, keep.any(axis=1)[:, None] & keep.any(axis=0)):
        return "", ""
    data = (z[0] - z[1])[keep].reshape(-1, int(keep.any(axis=0).sum()), 2)
    mean = data.mean(axis=1, keepdims=True)
    common = float(np.sum(mean**2) * data.shape[1])
    residual = float(np.sum((data - mean)**2))
    return common, residual


def stats(y, yref):
    diff = y[0] - y[1]
    refdiff = yref[0] - yref[1]
    d = float(np.linalg.norm(diff))
    e = float(np.linalg.norm(diff - refdiff))
    e0, e1 = (float(np.linalg.norm(v)) for v in y - yref)
    # 两次正演差的变化量不是连续解的误差上界。
    assert abs(d - np.linalg.norm(refdiff)) <= e + 1e-10
    return [d, 0.5 * math.erfc(d / math.sqrt(8)), bound(d), e0, e1, e]


def main():
    tic = time.perf_counter()
    err = layered_test()
    born_test()
    configs = [(48, 96), (48, 192), (48, 384), (96, 384), (144, 288), (144, 576)]
    rows = []
    w = 6
    fields = {}
    for L, n in configs:
        fields[L, n] = z = solve(L, n, w)
        print(f"width={2*w}, L={L}, n={n}, t={time.perf_counter()-tic:.1f}s", flush=True)
        for cut in CUTS:
            print(cut, round(float(np.linalg.norm(z[0, :cut] - z[1, :cut])), 7), flush=True)
    for name, keep in plans():
        cut = int(keep.any(axis=1).sum())
        ns = int(keep.any(axis=0).sum())
        for noise in NOISE:
            vals = {config: whiten(z, keep, noise) for config, z in fields.items()}
            for (L, n), y in vals.items():
                r = stats(y, vals[48, 192])
                r96 = stats(y, vals[96, 384])
                A, B = common_components(fields[L, n], keep)
                gamma, tau = NOISE[noise]
                if A != "" and not tau:
                    check = A/(1+(ns-1)*gamma) + B/(1-gamma)
                    assert abs(r[0]**2 - check) < 1.e-9
                r144 = stats(y, vals[144, 288])
                rows.append([2*w, L, n, L/n, name, ns, cut, int(keep.sum()), PERIODS[cut-1],
                             noise, *NOISE[noise], *r, *r96[-3:], *r144[-3:], err, A, B])
    with Path(__file__).with_suffix(".csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["width_km", "half_domain_km", "n_modes", "L_over_n_km",
                         "mask", "n_stations", "n_periods", "n_observations_per_channel",
                         "Tmax_s", "noise", "station_correlation", "shift_sd",
                         "d", "error_min", "width_min_S",
                         "model0_vs_L48_N192", "model1_vs_L48_N192", "contrast_vs_L48_N192",
                         "model0_vs_L96_N384", "model1_vs_L96_N384", "contrast_vs_L96_N384",
                         "model0_vs_L144_N288", "model1_vs_L144_N288", "contrast_vs_L144_N288",
                         "layered_max_sigma", "iid_d2_common", "iid_d2_residual"])
        writer.writerows(rows)
    print(f"{len(rows)} rows, t={time.perf_counter()-tic:.1f}s")


if __name__ == "__main__":
    main()


