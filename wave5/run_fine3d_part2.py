"""Wave 5: fine H/z_t=1 Maxwell responses at design periods 15 and 16."""
import os
import sys

sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"

import json
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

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

PERIOD_INDICES = (15, 16)
MODES = ("TM", "TE")
JOBS = [(p, mode) for p in PERIOD_INDICES for mode in MODES]
OFFSET_IDS = (0, 13)
LENGTH = 20.0  # Full strike length (km); H = 10 km, offset y = H/2.
M, EXTENT, AIR = configs["fine"]
JSON_PATH = SHARDS / "fine3d_part2.json"
NPZ_PATH = SHARDS / "fine3d_part2.npz"


def check_grid():
    check_design()
    assert IDS == [0, 1, 13, 47, 49, 62]
    assert (M, EXTENT, AIR) == (4, 120.0, 1e-8) and LENGTH / (2 * TOP) == 1.0
    assert np.array_equal(POS[MIRROR], abs(stations))
    # Every coarse interface, including both receiver lines, survives refinement.
    base = fv.grid(configs["base"][0], LENGTH, EXTENT)
    fine = fv.grid(M, LENGTH, EXTENT)
    for coarse_axis, fine_axis in zip(base, fine):
        assert np.array_equal(coarse_axis, fine_axis[::2])
    assert all(y in fine[1] for y in (0.0, LENGTH / 4, LENGTH / 2))


def solve_job(job):
    """Reuse one Green operator for all six geometries of a single source."""
    p, mode = job
    T = periods[p]
    sim = BlindMaxwell(mode, T, M, LENGTH, EXTENT, AIR)
    bias = fv.obs(sim.Zp, T) - fv.obs(fv.impedance_reference(T), T)
    centres, ports, diagnostics = [], {}, []
    for i in IDS:
        # solve calls BlindMaxwell.delta(i), including its geometry/volume tests.
        data, r = sim.solve(i)
        assert r["residual"] < 1e-6 and sim.centre_check < 1e-10, (p, mode, i)
        assert data.shape == (len(POS), 2)
        centres.append(data[MIRROR] - bias)
        if i in OFFSET_IDS:
            ports[i] = sim.port.copy()
        diagnostics.append(dict(
            period_idx=p, period_s=float(T), mode=mode, model_idx=i,
            model_id=models[i]["id"], nx=len(sim.x.d), ny=len(sim.y.d),
            nz=len(sim.z.d), unknowns=int(r["unknowns"]), iterations=int(r["iterations"]),
            residual=float(r["residual"]), primary_bias_max_sigma=float(max(abs(bias / fv.SIG))),
            centre_check_rel_err=float(sim.centre_check), seconds=float(r["seconds"]),
        ))
    return np.stack(centres), ports, bias, diagnostics


def assemble(results):
    arrays = dict(period_indices=np.array(PERIOD_INDICES), model_ids=np.array(IDS),
                  offset_model_ids=np.array(OFFSET_IDS))
    for mode in MODES:
        arrays["centre_" + mode] = np.stack([results[p, mode][0] for p in PERIOD_INDICES])

    checks, bias_diffs = [], []
    offsets = {mode: [] for mode in MODES}
    for p in PERIOD_INDICES:
        T = periods[p]
        bias = {mode: results[p, mode][2] for mode in MODES}
        bias_diffs.append(float(max(abs(bias["TM"] - bias["TE"]) / fv.SIG)))
        assert bias_diffs[-1] < 1e-12, (p, bias)
        for i in OFFSET_IDS:
            tm, te = (results[p, mode][1][i] for mode in MODES)
            # Combine complex fields before converting the two diagonal responses.
            z, cond, diff = offset_tensor(tm, te, T)
            for j, mode in enumerate(MODES):
                offsets[mode].append(fv.obs(z[MIRROR, j], T) - bias[mode])
            checks.append(dict(period_idx=p, period_s=float(T), model_idx=i,
                               model_id=models[i]["id"], tensor_cond=cond,
                               single_source_diff_sigma=diff))
    for mode in MODES:
        arrays["offset_" + mode] = np.stack(offsets[mode]).reshape(
            len(PERIOD_INDICES), len(OFFSET_IDS), len(stations), 2)
    return arrays, checks, max(bias_diffs)


def archive_check(arrays):
    # load reads strike_fine_stations.csv and subtracts strike_fine_primary.csv
    # primary-minus-exact by mode, length and period. Its first axis is truth.
    ref = strike_sweep.load("fine")
    count, worst = 0, 0.0
    for k, p in enumerate(PERIOD_INDICES):
        band_idx = np.flatnonzero(abs(strike_sweep.BAND - periods[p]) < 1e-12).item()
        for mode in MODES:
            for truth, i in enumerate(OFFSET_IDS):  # open, floor
                actual = arrays["centre_" + mode][k, IDS.index(i)]
                expected = ref[mode, LENGTH][truth, band_idx]
                assert actual.shape == expected.shape == (12, 2)
                err = abs(actual - expected) / fv.SIG
                assert np.isfinite(err).all()
                count += err.size
                worst = max(worst, float(err.max()))
    assert count == 192 and worst < 1e-7, (count, worst)
    return dict(compared_scalars=count, max_abs_diff_sigma=worst)


def validate(arrays, report):
    for key, ids in (("period_indices", PERIOD_INDICES), ("model_ids", IDS),
                     ("offset_model_ids", OFFSET_IDS)):
        assert arrays[key].dtype.kind in "iu" and np.array_equal(arrays[key], ids)
    for mode in MODES:
        for line, n in (("centre", 6), ("offset", 2)):
            a = arrays[line + "_" + mode]
            assert a.shape == (2, n, 12, 2) and a.dtype == np.float64
            assert np.isfinite(a).all() and np.max(abs(a[..., 1])) < 90
            assert np.array_equal(a, a[:, :, ::-1, :])  # reverse station axis only
    rows = report["solves"]
    assert [(r["period_idx"], r["mode"], r["model_idx"]) for r in rows] == [
        (p, mode, i) for p, mode in JOBS for i in IDS]
    for r in rows:
        assert r["model_id"] == models[r["model_idx"]]["id"]
        assert r["period_s"] == periods[r["period_idx"]]
        assert 0 <= r["residual"] < 1e-6 and 0 <= r["centre_check_rel_err"] < 1e-10
        assert r["iterations"] > 0 and r["unknowns"] > 0 and r["seconds"] > 0
    checks = report["offset_checks"]
    assert [(c["period_idx"], c["model_idx"]) for c in checks] == [
        (p, i) for p in PERIOD_INDICES for i in OFFSET_IDS]
    assert all(1 <= c["tensor_cond"] < 1e3 and c["single_source_diff_sigma"] >= 0
               for c in checks)
    assert report["archive_checks"] == archive_check(arrays)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O: the Maxwell geometry assertions are required.")
    start = perf_counter()
    check_grid()
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = dict(zip(JOBS, pool.map(solve_job, JOBS), strict=True))
    arrays, offsets, bias_diff = assemble(results)
    report = dict(
        shard="part2", command="python -B wave5/run_fine3d_part2.py",
        environment=dict(python=platform.python_version(), numpy=np.__version__,
                         scipy=scipy.__version__),
        grid=dict(name="fine", m=M, extent_km=EXTENT, air_Sm=AIR),
        aspect=LENGTH / (2 * TOP), length_km=LENGTH, period_indices=list(PERIOD_INDICES),
        periods_s=periods[list(PERIOD_INDICES)].tolist(), model_ids=IDS,
        solves=[row for job in JOBS for row in results[job][3]],
        offset_checks=offsets, archive_checks=archive_check(arrays),
    )
    validate(arrays, report)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    np.savez_compressed(NPZ_PATH, **arrays)
    JSON_PATH.write_text(payload, encoding="utf-8")

    saved = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    assert saved == report
    with np.load(NPZ_PATH, allow_pickle=False) as f:
        assert set(f.files) == set(arrays)
        reopened = {k: f[k] for k in f.files}
    assert all(np.array_equal(reopened[k], a) for k, a in arrays.items())
    validate(reopened, saved)
    rows, checks, archive = saved["solves"], saved["offset_checks"], saved["archive_checks"]
    print(f"part2: {len(rows)} fine solves, T={saved['periods_s']} s, H/z_t=1, y=0,5 km")
    print(f"max residual={max(r['residual'] for r in rows):.6e}, "
          f"centre relative error={max(r['centre_check_rel_err'] for r in rows):.6e}")
    print(f"TM/TE bias mismatch={bias_diff:.6e} sigma; {len(checks)} tensors, "
          f"max cond={max(c['tensor_cond'] for c in checks):.6g}")
    print(f"archive: {archive['compared_scalars']} scalars, "
          f"max abs difference={archive['max_abs_diff_sigma']:.6e} sigma")
    print("Reopened: centre (2,6,12,2), offset (2,2,12,2), TM/TE finite and symmetric.")
    print(f"{JSON_PATH}\n{NPZ_PATH}\nElapsed: {perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
