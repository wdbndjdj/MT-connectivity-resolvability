"""Read-only checks for Data S1. No inversion or field solver is called."""
import csv
import io
import math
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

import smooth_inversion_compare as inv
import strike_sweep as strike

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'


def table(name):
    with (DATA / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def equal(saved, computed, key):
    if isinstance(computed, (int, float, np.integer, np.floating)):
        x, y = float(saved), float(computed)
        assert math.isclose(x, y, rel_tol=1.e-7, abs_tol=2.e-8), (key, x, y)
    else:
        assert saved == str(computed), (key, saved, computed)


def compare(saved, computed, name):
    assert len(saved) == len(computed) > 0, name
    for i, (row, expected) in enumerate(zip(saved, computed)):
        assert row.keys() == expected.keys(), (name, i)
        for k, v in expected.items():
            equal(row[k], v, (name, i, k))


def inventory():
    """Parse every table and decompress every array, including pilot data."""
    csvs = sorted(DATA.rglob('*.csv')) + sorted((ROOT / 'pilot').rglob('*.csv'))
    arrays = sorted(DATA.rglob('*.npz'))
    assert len(csvs) >= 99 and len(arrays) >= 28
    for p in csvs:
        if p.stem in {'shift_TE', 'shift_TM', 'shift_Joint'}:
            # These matrices start with a commented description, not a header.
            matrix = np.loadtxt(p, delimiter=',')
            assert matrix.shape == (9, 16) and ((matrix >= 0) & (matrix <= 1)).all(), p.name
            continue
        with p.open(encoding='utf-8-sig', newline='') as f:
            rows = csv.reader(f, strict=True)
            header = next(rows)
            assert header and len(header) == len(set(header)) and all(header), p.name
            n = 0
            for n, row in enumerate(rows, start=1):
                assert len(row) == len(header) and any(row), (p.name, n)
            assert n, p.name
    count = 0
    for p in arrays:
        with np.load(p, allow_pickle=False) as z:
            assert z.files and len(set(z.files)) == len(z.files)
            for k in z.files:
                a = z[k]
                assert a.size and not a.dtype.hasobject, (p.name, k)
                count += 1
                if not np.issubdtype(a.dtype, np.number):
                    continue
                if k == 'direct_error':
                    # A sparse cross-check: NaN denotes a solve not repeated directly.
                    idx = 14 if p.stem.startswith('interp_') else 0
                    assert np.argwhere(np.isfinite(a)).tolist() == [[idx, t] for t in (0, 12, 16)]
                    assert not np.isinf(a).any() and np.nanmax(abs(a)) < 1.e-7
                else:
                    assert np.isfinite(a).all(), (p.name, k)
    print(f'PASS {len(csvs)} CSV tables, {len(arrays)} NPZ files, {count} arrays')


def smooth():
    truth, obs, meta = inv.inputs()
    summaries = []
    refined = table('smooth_refined')
    assert [r['case'] for r in refined] == list(inv.CASES)
    for i, key in enumerate(inv.CASES):
        with np.load(DATA / f'smooth_{key}.npz', allow_pickle=False) as z:
            m, cover, n = z['log_rho'], float(z['cover']), int(z['steps'])
            assert m.shape == (inv.P,) and int(z['seed']) == inv.SEED
            for field, target in [('observation', obs[i]), ('truth_mean', truth[i]),
                                  ('periods', inv.periods), ('stations', inv.stations),
                                  ('x_edges', inv.X), ('z_edges', inv.Z), ('scales', inv.SCALE)]:
                np.testing.assert_allclose(z[field], target, rtol=0., atol=1.e-9)
            assert z['predicted'].shape == obs[i].shape and obs[i].size == 816
            row = inv.summarize(key, meta[i], m, cover, z['predicted'], obs[i], n)
        assert abs(row['wrms'] - inv.TARGET) <= inv.TOL, key
        summaries.append(row)
        hist = table(f'smooth_{key}_history')
        assert [int(r['step']) for r in hist] == list(range(n + 1)), key
        for field, val in [('wrms', row['wrms']), ('roughness', row['roughness']),
                           ('rho_min', np.exp(m.min())), ('rho_max', np.exp(m.max()))]:
            equal(hist[-1][field], val, (key, field))
        r = refined[i]
        equal(r['wrms'], row['wrms'], key)
        equal(r['joint_norm'], math.hypot(float(r['te_norm']), float(r['tm_norm'])), key)
        assert float(r['max_abs_sigma']) <= float(r['joint_norm'])
        assert abs(float(r['wrms_refined']) - row['wrms']) <= float(r['joint_norm']) / math.sqrt(816) + 1.e-9
    compare(table('smooth_summary'), summaries, 'smooth_summary')
    jac = table('smooth_jacobian')
    assert len(jac) == 4 and {(r['direction'], r['mode']) for r in jac} == {
        (d, m) for d in ('random', 'seam') for m in ('TE', 'TM')}
    for r in jac:
        assert 0 <= float(r['rel_error']) < 1.e-5
        assert math.isclose(float(r['norm_fd']), float(r['norm_adjoint']), rel_tol=1.e-5)
    print('PASS seeded observations, three image paths, WRMS, decisions, histories and sensitivity summaries')


def sweep():
    """Recompute statistical transfers from receiver tables, intercepting writes."""
    seen = set()

    def check(path, records):
        assert path.stem not in seen
        compare(table(path.stem), records, path.stem)
        seen.add(path.stem)

    with patch.object(strike, 'write', check), redirect_stdout(io.StringIO()):
        strike.analyse()
    assert seen == {'strike_' + x for x in ('detail', 'summary', 'checks', 'sensitivity')}
    print('PASS strike receiver tables, conditional transfers, balanced risks and grid diagnostics')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O: assertions are required.')
    inventory()
    smooth()
    sweep()
