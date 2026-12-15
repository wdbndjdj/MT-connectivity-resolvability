"""Wave 5: H/z_t=1 fine-grid blind tests, periods 12, 13 and 14.

From the project root: python -B wave5/run_fine3d_part1.py
Only the parent process writes the two part1 data files.
"""
import os
import sys

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import json
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent if (HERE.parent / "wave4_3d_blind.py").is_file() else (HERE.parents[1] / "MT-connectivity-GJI")
SHARDS = (HERE / "shards") if (HERE.parent / "wave4_3d_blind.py").is_file() else HERE
sys.path.insert(0, str(REPO))

import numpy as np
import scipy
from wave4_3d_blind import (
    BlindMaxwell, offset_tensor, MIRROR, POS, IDS, TOP, fv, models, periods,
    stations, check_design,
)
from fv3d_run import configs
import strike_sweep

PERIOD_INDICES = (12, 13, 14)
MODES = ("TM", "TE")  # offset_tensor returns these two columns in this order.
OFFSET_IDS = (0, 13)
ASPECT = 1.0
LENGTH = 2 * TOP * ASPECT
JSON_PATH = SHARDS / "fine3d_part1.json"
NPZ_PATH = SHARDS / "fine3d_part1.npz"


def check_inputs():
    if not __debug__:
        raise RuntimeError("The Maxwell geometry and convergence assertions must be enabled.")
    check_design()
    assert configs["fine"] == (4, 120.0, 1.e-8) and LENGTH == 20.0
    assert list(IDS) == [0, 1, 13, 47, 49, 62]
    assert all(models[i]["id"] == f"M{i:03d}" for i in IDS)
    assert np.array_equal(POS[MIRROR], abs(stations))
    assert PERIOD_INDICES == tuple(strike_sweep.PERIOD_INDICES[:3])
    # All material interfaces and both observation lines stay on the same grid
    # planes as the base run; the fine mesh bisects each base cell.
    base = fv.grid(configs["base"][0], LENGTH, configs["base"][1])
    fine = fv.grid(configs["fine"][0], LENGTH, configs["fine"][1])
    assert all(np.array_equal(f[::2], b) for f, b in zip(fine, base))
    assert all(y in fine[1] for y in (0., LENGTH / 4, LENGTH / 2))


def solve_period(pidx):
    """Reuse each mode's Green operator; keep the two off-axis source ports."""
    T = float(periods[pidx])
    m, extent, air = configs["fine"]
    print(f"p{pidx} T={T:.16g} s: starting worker {os.getpid()}", flush=True)
    solves, checks = [], []
    centre, offset, ports, bias, zp = {}, {}, {}, {}, {}
    for mode in MODES:
        sim = BlindMaxwell(mode, T, m, LENGTH, extent, air)
        nx, ny, nz = (len(axis.d) for axis in (sim.x, sim.y, sim.z))
        assert (nx, ny, nz) == (72, 46, 94)
        zp[mode] = sim.Zp
        bias[mode] = fv.obs(sim.Zp, T) - fv.obs(fv.impedance_reference(T), T)
        bias_max = float(np.max(abs(bias[mode] / fv.SIG)))
        centre[mode] = np.empty((len(IDS), len(stations), 2), dtype=np.float64)
        for k, i in enumerate(IDS):
            # Maxwell.solve calls self.delta(i): BlindMaxwell checks exact polygon
            # boundaries, integrated conductivity contrast and finite strike length.
            data, r = sim.solve(i)
            assert r["residual"] < 1.e-6 and sim.centre_check < 1.e-10
            assert data.shape == (len(POS), 2)
            centre[mode][k] = data[MIRROR] - bias[mode]
            if i in OFFSET_IDS:
                ports[i, mode] = sim.port.copy()
            solves.append(dict(
                period_idx=pidx, period_s=T, mode=mode, model_idx=i,
                model_id=models[i]["id"], nx=nx, ny=ny, nz=nz,
                unknowns=int(r["unknowns"]), iterations=int(r["iterations"]),
                residual=float(r["residual"]), primary_bias_max_sigma=bias_max,
                centre_check_rel_err=float(sim.centre_check), seconds=float(r["seconds"]),
            ))
        print(f"p{pidx} {mode}: 6 solves; bias_{mode}={bias[mode].tolist()}", flush=True)
        del sim

    # fv3d.Maxwell computes Zp only from the vertical primary. Wave 4 used
    # the final (TE) bias for both offset columns. Verify exact equivalence
    # before applying the explicitly indexed correction to each mode.
    mismatch = float(np.max(abs(bias["TM"] - bias["TE"]) / fv.SIG))
    assert zp["TM"] == zp["TE"] and mismatch == 0., (pidx, zp, bias, mismatch)
    for i in OFFSET_IDS:
        z, cond, diff = offset_tensor(ports[i, "TM"], ports[i, "TE"], T)
        checks.append(dict(
            period_idx=pidx, period_s=T, model_idx=i, model_id=models[i]["id"],
            tensor_cond=cond, single_source_diff_sigma=diff,
        ))
        for j, mode in enumerate(MODES):
            offset.setdefault(mode, []).append(fv.obs(z[MIRROR, j], T) - bias[mode])
    return centre, offset, solves, checks


def compare_archive(arrays):
    # load reads strike_fine_stations.csv and subtracts the matching archived
    # primary-minus-exact once, keyed by mode, strike, period and station.
    archive = strike_sweep.load("fine")
    band = [tuple(strike_sweep.PERIOD_INDICES).index(p) for p in PERIOD_INDICES]
    assert np.array_equal(strike_sweep.BAND[band], periods[list(PERIOD_INDICES)])
    count, worst = 0, 0.
    for mode in MODES:
        for j, i in enumerate(OFFSET_IDS):  # archived truths: open, floor
            ref = archive[mode, LENGTH][j, band]
            new = arrays["centre_" + mode][:, IDS.index(i)]
            assert ref.shape == new.shape == (3, 12, 2)
            diff = abs((new - ref) / fv.SIG)
            assert np.isfinite(diff).all()
            count += diff.size
            worst = max(worst, float(diff.max()))
    assert count == 288 and worst < 1.e-7, (count, worst)
    return dict(compared_scalars=count, max_abs_diff_sigma=worst)


def check_arrays(arrays):
    axes = dict(period_indices=PERIOD_INDICES, model_ids=IDS, offset_model_ids=OFFSET_IDS)
    assert set(arrays) == set(axes) | {f"{line}_{m}" for line in ("centre", "offset")
                                      for m in MODES}
    for name, expected in axes.items():
        assert arrays[name].dtype.kind in "iu" and np.array_equal(arrays[name], expected)
    for line, n in (("centre", 6), ("offset", 2)):
        for mode in MODES:
            a = arrays[f"{line}_{mode}"]
            assert a.dtype == np.float64 and a.shape == (3, n, 12, 2)
            assert np.isfinite(a).all() and np.max(abs(a[..., 1])) < 90
            assert np.array_equal(a, a[:, :, ::-1, :])


def main():
    check_inputs()
    with ProcessPoolExecutor(max_workers=3) as pool:
        # map preserves the requested period order even if p14 finishes first.
        results = list(pool.map(solve_period, PERIOD_INDICES))

    arrays = dict(period_indices=np.array(PERIOD_INDICES, dtype=np.int64),
                  model_ids=np.array(IDS, dtype=np.int64),
                  offset_model_ids=np.array(OFFSET_IDS, dtype=np.int64))
    for col, line in enumerate(("centre", "offset")):
        for mode in MODES:
            arrays[f"{line}_{mode}"] = np.stack([result[col][mode] for result in results])
    check_arrays(arrays)
    solves = [row for result in results for row in result[2]]
    checks = [row for result in results for row in result[3]]
    assert [(s["period_idx"], s["mode"], s["model_idx"]) for s in solves] == [
        (p, mode, i) for p in PERIOD_INDICES for mode in MODES for i in IDS]
    assert [(c["period_idx"], c["model_idx"]) for c in checks] == [
        (p, i) for p in PERIOD_INDICES for i in OFFSET_IDS]
    m, extent, air = configs["fine"]
    report = dict(
        shard="part1", command="python -B wave5/run_fine3d_part1.py",
        environment=dict(python=platform.python_version(), numpy=np.__version__,
                         scipy=scipy.__version__),
        grid=dict(name="fine", m=m, extent_km=extent, air_Sm=air),
        aspect=ASPECT, length_km=LENGTH, period_indices=list(PERIOD_INDICES),
        periods_s=periods[list(PERIOD_INDICES)].tolist(), model_ids=list(IDS),
        solves=solves, offset_checks=checks, archive_checks=compare_archive(arrays),
    )
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    np.savez_compressed(NPZ_PATH, **arrays)
    JSON_PATH.write_text(encoded, encoding="utf-8")

    saved = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    assert saved == report and len(saved["solves"]) == 36 and len(saved["offset_checks"]) == 6
    with np.load(NPZ_PATH, allow_pickle=False) as data:
        reopened = {key: data[key] for key in data.files}
    check_arrays(reopened)
    assert all(np.array_equal(reopened[k], a) for k, a in arrays.items())
    assert compare_archive(reopened) == saved["archive_checks"]
    print("36 fine solves; 6 full-tensor checks at y=5 km; TM/TE Zp identical, bias gap=0 sigma")
    print(f"Max residual={max(s['residual'] for s in solves):.6g}, "
          f"centre error={max(s['centre_check_rel_err'] for s in solves):.6g}, "
          f"tensor condition={max(c['tensor_cond'] for c in checks):.6g}")
    print(f"Archive: {saved['archive_checks']['compared_scalars']} scalars, "
          f"max difference={saved['archive_checks']['max_abs_diff_sigma']:.9g} sigma")
    print("Reopened JSON and NPZ; finite, symmetric float64 centre (3,6,12,2), offset (3,2,12,2).")
    print(JSON_PATH)
    print(NPZ_PATH)


if __name__ == "__main__":
    main()
