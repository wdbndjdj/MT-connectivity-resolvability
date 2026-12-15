"""二维 TM 桥位的填缝与裁翼对照。运行 python -B bridge_control.py。"""
import csv
import math
from pathlib import Path
import time
import tm_check as tm  # 先加载 mt2d_pair 以保证 BLAS 单线程
import numpy as np

base = tm.base
# 仅改变指定的 1 km 厚切片。区间为横向 |x| (km)。
PARTS = dict(D=(1., 7.), F=(0., 7.), W=(1., 6.), C=(0., 6.),
             G1=(.5, 6.5), G05=(.25, 6.25))
PROFILES = {"open": (("D", 5.),)}
for name in ("F", "W", "C", "G1", "G05"):
    PROFILES["floor_" + name] = (("D", 4.), (name, 1.))
    PROFILES["roof_" + name] = ((name, 1.), ("D", 4.))
assert all(PARTS[k][1]-PARTS[k][0] == 6 for k in ("D", "C", "G1", "G05"))
norm = np.linalg.norm


def cos(a, b):
    return float(a @ b / (norm(a)*norm(b)))


def measurements(data, where):
    def diff(key):
        return (data[where+"_"+key] - data["open"]).ravel()
    f, w, c, g, h = map(diff, ("F", "W", "C", "G1", "G05"))
    interaction = c-f-w
    # 三项向 C 方向的带符号投影之和为 1；不解释成独立的信号能量。
    shares = [(a@c)/(c@c) for a in (f, w, interaction)]
    assert abs(sum(shares)-1) < 1.e-9
    # 允许裁翼和两种缩缝共三个断开扰动方向作自由线性拟合，仅作灵敏度诊断。
    X = np.column_stack((w, g, h))
    residual = c - X @ np.linalg.lstsq(X, c, rcond=None)[0]
    return dict(d_fill=norm(f), d_wings=norm(w), d_both=norm(c),
                d_additive=norm(f+w), d_interaction=norm(interaction),
                cos_fill_both=cos(f,c), cos_wings_both=cos(w,c), cos_fill_wings=cos(f,w),
                proj_fill=shares[0], proj_wings=shares[1], proj_interaction=shares[2],
                d_both_vs_fill=norm(c-f), d_both_vs_wings=norm(c-w),
                d_gap1=norm(g), d_gap05=norm(h), cos_gap1_both=cos(g,c),
                cos_gap05_both=cos(h,c), d_both_vs_gap1=norm(c-g),
                d_both_vs_gap05=norm(c-h),
                error_both_vs_gap05=.5*math.erfc(norm(c-h)/math.sqrt(8)),
                d_free_linear_resid=norm(residual))


def run():
    start = time.perf_counter()
    rows = []
    for L, n, first in [(48,192,0), (96,384,0), (48,384,14), (96,576,14)]:
        periods = base.PERIODS[first:]
        raw = [tm.one(T,L,n,PROFILES,PARTS) for T in periods]
        z = np.array([[v[k] for v in raw] for k in PROFILES])/base.SCALES
        assert np.all(np.isfinite(z)) and np.max(abs(z - z[:,:,::-1])) < 1.e-8
        windows = [(14,17), (14,15), (15,16), (16,17)]
        if first == 0:
            windows += [(0,17), (0,15)]
        for i,j in windows:
            for noise in ("iid", "both"):
                mask = ((periods >= base.PERIODS[i]) & (periods <= base.PERIODS[j-1]))[:,None]
                mask = np.broadcast_to(mask, z.shape[1:3])
                data = dict(zip(PROFILES, base.whiten(z,mask,noise)))
                for where in ("floor","roof"):
                    r = measurements(data, where)
                    rows.append(dict(L=L,n=n,Tmin_s=base.PERIODS[i],Tmax_s=base.PERIODS[j-1],
                                     n_periods=j-i,noise=noise,bridge=where,**r))
                    if where == "floor" and noise == "iid" and j-i in (17,3):
                        print(L,n,j-i,"periods",round(time.perf_counter()-start,1),r,flush=True)
        with Path(__file__).with_suffix(".csv").open("w",encoding="utf-8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    with Path(__file__).with_name("tm_check.csv").open(encoding="utf-8") as f:
        ref = {(int(r["L"]),int(r["n"]),float(r["Tmax"]),r["noise"],r["bridge"]):
               float(r["d"]) for r in csv.DictReader(f)}
    errors = [abs(r["d_both"]-ref[r["L"],r["n"],r["Tmax_s"],r["noise"],r["bridge"]])
              for r in rows if r["n_periods"] in (15,17)]
    assert max(errors) < 1e-8
    print(len(rows),"rows. max difference vs tm_check.csv",max(errors),flush=True)


if __name__ == "__main__":
    run()
