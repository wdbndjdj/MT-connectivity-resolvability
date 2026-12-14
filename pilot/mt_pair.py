"""一维 MT 模型对的可辨识性与区间宽度下界。Python 3.9+，仅用标准库。

python mt_pair.py --draws 1000000
python mt_pair.py --shift-sd 0.2 --draws 0

模型 0 和 1 等概率。包含两个电导真值的连续区间至少要跨越它们的差。
下界针对这一对的平均覆盖和平均宽度。其他总体的边际覆盖不保证这对也达标。
原理和局限见 ../notes/calibration.md。该脚本不训练神经网络，也不读取实测数据。
"""
import argparse
import cmath
import math
import random
from statistics import NormalDist


NORMAL = NormalDist()
MU0 = 4e-7 * math.pi
PERIODS = tuple(10 ** (i / 4) for i in range(-12, 13))
SIGMA_LNRHO = 0.05
SIGMA_PHASE_DEG = 1.5
LAYER_RHO = (1.0, 4.0)
LAYER_H = 5000.0  # metres


def forward(period, middle_rho):
    """半空间向上递推，双曲正切式和反射系数式相互核对。"""
    a = 1j * 2 * math.pi * MU0 / period
    z = z_ref = cmath.sqrt(a * 300.0)
    for rho, thickness in ((middle_rho, LAYER_H), (100.0, 10000.0)):
        intrinsic = cmath.sqrt(a * rho)
        kh = cmath.sqrt(a / rho) * thickness
        u = cmath.tanh(kh)
        z = intrinsic * (z + intrinsic * u) / (intrinsic + z * u)
        reflected = (intrinsic - z_ref) / (intrinsic + z_ref) * cmath.exp(-2 * kh)
        z_ref = intrinsic * (1 - reflected) / (1 + reflected)
    if abs(z / z_ref - 1) > 1e-11:
        raise ArithmeticError("The two impedance recursions disagree")
    return math.log(abs(z) ** 2 / abs(a)), math.degrees(cmath.phase(z))


def distances(shift_sd):
    """静态位移为该站所有 ln(rho_a) 共享的零均值高斯量，标准差固定。

    协方差为 s^2 I + shift_sd^2 11^T。将差值分为均值向量和正交剩余项。
    """
    logs = []
    phase_sq = 0.0
    for t in PERIODS:
        (r0, p0), (r1, p1) = (forward(t, rho) for rho in LAYER_RHO)
        logs.append(r0 - r1)
        phase_sq += ((p0 - p1) / SIGMA_PHASE_DEG) ** 2
        n = len(logs)
        avg = math.fsum(logs) / n
        log_sq = math.fsum((x - avg) ** 2 for x in logs) / SIGMA_LNRHO**2
        log_sq += n * avg**2 / (SIGMA_LNRHO**2 + n * shift_sd**2)
        yield t, math.sqrt(log_sq + phase_sq)


def bound(d, alpha):
    """同协方差高斯、等先验、两目标值。返回错误率、同时包含率下界、判别阈值。"""
    q = NORMAL.inv_cdf(1.0 - alpha)
    p_error = 0.5 * math.erfc(d / math.sqrt(8))
    p_both = max(0.0, NORMAL.cdf(q - d) - alpha)
    return p_error, p_both, max(0.0, q - d / 2)


def check_mc(d, threshold, draws, rng):
    """对称性下用模型 0 的判别轴分布即可核验两个模型的混合平均。"""
    if not draws:
        return "-", "-"
    covered = both = 0
    for _ in range(draws):
        s = rng.gauss(-d / 2, 1.0)
        covered += s <= threshold
        both += abs(s) <= threshold
    return f"{covered / draws:.6f}", f"{both / draws:.6f}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--alpha", type=float, default=0.1, help="目标未覆盖率")
    p.add_argument("--shift-sd", type=float, default=0.0, help="共用 ln 视电阻率静态位移的标准差")
    p.add_argument("--draws", type=int, default=100000, help="每个截止周期的投影模拟数，0 只算解析值")
    p.add_argument("--seed", type=int, default=20261212)
    a = p.parse_args()
    if not 0.0 < a.alpha < 0.5 or 1.0 - a.alpha == 1.0:
        p.error("alpha must be numerically distinguishable from zero and below 0.5")
    if a.draws < 0 or not math.isfinite(a.shift_sd) or not 0 <= a.shift_sd <= 1e100:
        p.error("draws and shift-sd must be non-negative, with finite and representable variance")
    g0, g1 = (LAYER_H / r for r in LAYER_RHO)
    rng = random.Random(a.seed)
    print(f"# alpha={a.alpha:g}, shift_sd={a.shift_sd:g}, draws={a.draws}, seed={a.seed}")
    print("Tmax_s,d,error_min,both_min,width_min_S,width_min_log10S,coverage_MC,both_MC")
    for i, (t, d) in enumerate(distances(a.shift_sd)):
        if i not in (10, 11, 12, 13, 14, 15, 16, 24):
            continue
        err, both, threshold = bound(d, a.alpha)
        cov_mc, both_mc = check_mc(d, threshold, a.draws, rng)
        print(f"{t:.6f},{d:.7f},{err:.7g},{both:.7f},{abs(g0 - g1) * both:.2f},"
              f"{abs(math.log10(g0 / g1)) * both:.6f},{cov_mc},{both_mc}")


if __name__ == "__main__":
    main()
