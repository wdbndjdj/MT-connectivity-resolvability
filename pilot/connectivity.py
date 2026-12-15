"""等量导体的 TE 拓扑二点检验。与 mt2d_pair.py 同目录，运行 python -B connectivity.py。"""
import csv
from pathlib import Path
import math
import time
import mt2d_pair as base   # 在加载 NumPy 前设置 BLAS 单线程
import numpy as np

# C 为满中央的一条横带，D 为中间留缝的两条竖带。每一深度均有 12 km 导体。
RHO = 1.
PARTS = {"C": (0., 6.), "D": (1., 7.)}
PROFILES = {
    "open": (("D", 5.),),
    "roof": (("C", 1.), ("D", 4.)),
    "floor": (("D", 4.), ("C", 1.)),
}


def solve_one(T, L, n, profiles=PROFILES):
    """从底向上递推各层的导纳 Y，q=-dE/dz=YE。z 向下为正，长度 km。"""
    k, _, phi = base.geometry(L, n, 6.)
    a = 1j * (2 * math.pi * base.MU * 1e6 / T)
    p = np.sqrt(k**2 + a / 100)
    b = np.sqrt(k**2 + a / 300)
    ds = np.exp(-10*p)
    r = (p-k)/(p+k)
    g, h = 1 + r*ds**2, 1 - r*ds**2
    f = np.zeros(n, dtype=complex)
    f[0] = ds[0]
    modes = {}
    values = {}
    for name, layers in profiles.items():
        Y = None
        for part, thick in reversed(layers):
            if part not in modes:
                lo, hi = PARTS[part]
                gram = base.geometry(L, n, hi)[1] - base.geometry(L, n, lo)[1]
                A = np.diag(b**2) + a * (1/RHO - 1/300) * gram
                lam, V = np.linalg.eig(A)
                modes[part] = (V, np.sqrt(lam))
            V, s = modes[part]
            vs = V*s
            t = np.exp(-thick*s)
            yv = b[:, None]*V if Y is None else Y@V
            R = np.linalg.solve(vs + yv, (vs - yv) * t)
            M = V + (V*t)@R
            N = vs - (vs*t)@R
            Y = np.linalg.solve(M.T, N.T).T
        E = np.linalg.solve(Y + np.diag(p*h/g), 2*p*f/g)
        up = (E-f)/g
        surface = (1+r)*ds*up
        surface[0] += 1
        deriv = -k*surface
        deriv[0] = p[0]
        Z = (a / 1000) * (phi @ surface) / (phi @ deriv)
        values[name] = np.column_stack((np.log(abs(Z)**2 / abs(a * 1e-6)), np.angle(Z, deg=True)))
    return values


def solve(L, n):
    raw = [solve_one(T, L, n) for T in base.PERIODS]
    z = np.array([[v[name] for v in raw] for name in PROFILES])
    assert np.all(np.isfinite(z)) and np.max(abs(z[..., 1])) < 90
    assert np.max(abs(z - z[:, :, ::-1])) < 1.e-9
    return z/base.SCALES


CONFIGS = [(48, 96), (48, 192), (96, 384), (144, 288), (144, 576)]
NOISE = {"iid": ("iid", 1.), "iid_quarter": ("iid", .25), "iid_half": ("iid", .5),
         "iid_double": ("iid", 2.), **{k: (k, 1.) for k in base.NOISE if k != "iid"}}


def tests():
    # 从单层到人为拆分再拼回，并与原始单层正演直接比较。
    variants = {"wide": (("C", 5.),), "split": (("C", 3.), ("C", 2.)),
                "gapped": PROFILES["open"], "split_gap": (("D", 1.), ("D", 4.))}
    e = 0.
    for T in base.PERIODS:
        y = solve_one(T, 48, 96, variants)
        ref = base.response(T, RHO, 48, 96, 6)
        for a, b in [(y["wide"], ref), (y["split"], ref), (y["gapped"], y["split_gap"])]:
            e = max(e, float(np.max(abs((a-b)/base.SCALES))))
    assert e < 1e-8
    print("split or baseline, max error / sigma", e, flush=True)
    return e


def metrics(Y):
    # 三个白化均值依次为断开、顶桥、底桥。用同一个断开模型计算迁移误差。
    u, v = Y[1:]-Y[0]
    for where, diff, trained in [("roof", u, v), ("floor", v, u)]:
        d = float(np.linalg.norm(diff))
        t = float(np.linalg.norm(trained))
        cos_angle = float(np.sum(diff*trained)/(d*t))
        fpr = 0.5*math.erfc(t / math.sqrt(8))
        miss = base.NORMAL.cdf(t/2-d*cos_angle)
        yield dict(bridge=where, d=d, error_min=0.5*math.erfc(d / math.sqrt(8)),
                   max_power_fpr05=base.NORMAL.cdf(d+base.NORMAL.inv_cdf(.05)),
                   d_lnrho=float(np.linalg.norm(diff[:, 0])),
                   d_phase=float(np.linalg.norm(diff[:, 1])),
                   both_labels_min90=max(0., base.NORMAL.cdf(base.Q-d)-.1),
                   d_roof_floor=float(np.linalg.norm(u-v)), cos_angle=cos_angle,
                   transfer_fpr=fpr, transfer_miss=miss, transfer_error=(fpr+miss)/2)


def run():
    start = time.perf_counter()
    e = tests()
    fields = {}
    for (L,n) in CONFIGS:
        z = fields[L,n] = solve(L, n)
        print(L, n, round(time.perf_counter()-start, 2), "s",
              [float(np.linalg.norm(u)) for u in z[1:] - z[0]], flush=True)
    rows = []
    for cut in base.CUTS:
        for mask in ("all", "inner6", "outer6"):
            keep = (np.arange(len(base.PERIODS))[:, None] < cut) & base.MASKS[mask]
            for scenario, (cov, scale) in NOISE.items():
                ys = {key: base.whiten(z, keep, cov)/scale for key,z in fields.items()}
                for (L,n), y in ys.items():
                    for j, r in enumerate(metrics(y), 1):
                        assert abs(r["d"]**2 - r["d_lnrho"]**2 - r["d_phase"]**2) < 1e-9
                        row = dict(L=L, n=n, Tmax_s=base.PERIODS[cut-1], n_periods=cut,
                                   mask=mask, n_stations=int(keep.any(axis=0).sum()),
                                   noise=scenario, sigma_factor=scale,
                                   gamma=base.NOISE[cov][0], shift_sd=base.NOISE[cov][1], **r)
                        for (u,m) in [(48,96),(48,192),(96,384),(144,288)]:
                            delta = y - ys[u,m]
                            for label, vector in [("open",delta[0]),("connected",delta[j]),
                                                  ("contrast",delta[j]-delta[0])]:
                                row[f"{label}_vs_L{u}_N{m}"] = float(np.linalg.norm(vector))
                        row["split_max_sigma"] = e
                        rows.append(row)
    with Path(__file__).with_suffix(".csv").open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    print(len(rows), "rows,", round(time.perf_counter()-start, 2), "s", flush=True)


if __name__ == "__main__":
    run()
