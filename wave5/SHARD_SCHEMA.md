# Wave 5 Shard Data Contract

All commands are run from the repository root directory.
The Wave 4 baseline files under `data/` (`umatilla_profile_*`, `wave4_3d_*`, `strike_*`) are read-only reference inputs and must not be overwritten.

## 1. Umatilla Multi-Start Shards
Producer scripts and archived shard outputs for `<tag>` in `{reported, 5pct, 10pct_L2, 10pct_IRLS}`:
- Script: `wave5/run_uma_<tag>.py`
- Archived shard JSON: `wave5/shards/uma_<tag>.json`
- Archived shard NPZ: `wave5/shards/uma_<tag>.npz`

### JSON structure (`wave5/shards/uma_<tag>.json`)
```json
{
  "shard": "<tag>",
  "command": "python -B wave5/run_uma_<tag>.py",
  "environment": {"python": "...", "numpy": "...", "scipy": "..."},
  "config": {
    "max_steps": 240,
    "step_tol": 1e-5,
    "pg_tol": 1e-5,
    "lambda": 4.0,
    "tv_eps": 0.05,
    "j_consistency_tol": 1e-6,
    "masks_source": "data/umatilla_profile_models.npz"
  },
  "groups": [
    {
      "error_model": "reported|5pct|10pct",
      "error_idx": 0,
      "regularizer": "L2|L1_IRLS",
      "reg_idx": 0,
      "wave4_baseline": {
        "wrms_free": 0.0, "j_free": 0.0, "steps_free": 60, "stop_free": "...", "pg_free": 0.0,
        "wrms_conn": 0.0, "j_conn": 0.0, "steps_conn": 0, "stop_conn": "...", "pg_conn": 0.0,
        "wrms_disconn": 0.0, "j_disconn": 0.0, "steps_disconn": 0, "stop_disconn": "...", "pg_disconn": 0.0,
        "delta_wrms": 0.0
      },
      "runs": [
        {
          "run_id": "free_halfspace_100",
          "phase": "multistart_free|closure_free|final_constrained|start_constrained_check",
          "init_label": "halfspace_100|wave4_free|wave4_conn_unconstrained|wave4_disconn_unconstrained|best_free|closure_from_conn|closure_from_disconn",
          "constraint": "free|connected|disconnected",
          "steps": 0,
          "stop_reason": "stationary|stable_objective_and_wrms|iteration_limit",
          "final_pg": 0.0,
          "final_j": 0.0,
          "final_wrms": 0.0,
          "final_chi2": 0.0,
          "wrms_te": 0.0,
          "wrms_tm": 0.0,
          "bottleneck_ohm_m": 0.0,
          "replay_abs_wrms_error": 0.0,
          "runtime_s": 0.0,
          "npz_key": "<unique key prefix in .npz>"
        }
      ],
      "selected_best_free_run_id": "...",
      "selected_conn_run_id": "...",
      "selected_disconn_run_id": "...",
      "closure_rounds": 0,
      "j_free_le_min_constrained": true,
      "j_free_minus_min_constrained": 0.0,
      "gate_metrics": { "... exact dict from fpd.gate_metrics() ..." },
      "refined_check": {
        "refined_wrms_free": 0.0,
        "refined_wrms_conn": 0.0,
        "refined_wrms_disconn": 0.0,
        "refined_delta_wrms": 0.0,
        "refined_delta_chi2": 0.0,
        "refined_verdict": "..."
      },
      "per_start_sign_audit": [
        {
          "init_label": "...",
          "free_j": 0.0, "free_wrms": 0.0,
          "conn_j": 0.0, "conn_wrms": 0.0,
          "disconn_j": 0.0, "disconn_wrms": 0.0,
          "delta_wrms": 0.0
        }
      ],
      "notes": "..."
    }
  ]
}
```
### NPZ structure (`wave5/shards/uma_<tag>.npz`)
For every run in `runs`, using its `npz_key`:
- `<npz_key>__log_rho`: shape `(15, 26)` float64
- `<npz_key>__predicted`: shape `(2, 20, 8, 2)` float64
- `<npz_key>__trace`: shape `(steps + 1, 9)` float64 (matching `fpd.TRACE` column order, without truncation)

## 2. 3-D Fine-Grid H/zt = 1 Shards
Producer scripts and archived shard outputs:
- Part 1 (period indices `12, 13, 14`): `wave5/run_fine3d_part1.py` -> `wave5/shards/fine3d_part1.json` & `.npz`
- Part 2 (period indices `15, 16`): `wave5/run_fine3d_part2.py` -> `wave5/shards/fine3d_part2.json` & `.npz`

### JSON structure (`wave5/shards/fine3d_part{1,2}.json`)
```json
{
  "shard": "part1|part2",
  "command": "python -B wave5/run_fine3d_part{1,2}.py",
  "environment": {"python": "...", "numpy": "...", "scipy": "..."},
  "grid": {"name": "fine", "m": 4, "extent_km": 120.0, "air_Sm": 1e-8},
  "aspect": 1.0,
  "length_km": 20.0,
  "period_indices": [12, 13, 14],
  "periods_s": [],
  "model_ids": [0, 1, 13, 47, 49, 62],
  "solves": [
    {
      "period_idx": 12, "period_s": 1.0, "mode": "TM|TE", "model_idx": 0, "model_id": "M000",
      "nx": 0, "ny": 0, "nz": 0, "unknowns": 0, "iterations": 0, "residual": 0.0,
      "primary_bias_max_sigma": 0.0, "centre_check_rel_err": 0.0, "seconds": 0.0
    }
  ],
  "offset_checks": [
    {
      "period_idx": 12, "period_s": 1.0, "model_idx": 0, "model_id": "M000",
      "tensor_cond": 0.0, "single_source_diff_sigma": 0.0
    }
  ],
  "archive_checks": {
    "compared_scalars": 0,
    "max_abs_diff_sigma": 0.0
  }
}
```
### NPZ structure (`wave5/shards/fine3d_part{1,2}.npz`)
- `period_indices`: 1D int array (`[12, 13, 14]` or `[15, 16]`)
- `model_ids`: 1D int array `[0, 1, 13, 47, 49, 62]`
- `centre_TE`: shape `(n_periods, 6, 12, 2)` float64 (bias-corrected, full 12-station mirrored array, ordered by `period_indices` and `model_ids`)
- `centre_TM`: shape `(n_periods, 6, 12, 2)` float64
- `offset_model_ids`: 1D int array `[0, 13]`
- `offset_TE`: shape `(n_periods, 2, 12, 2)` float64 (bias-corrected full-tensor `E C^{-1}` readout at `y = H/2 = 5 km`)
- `offset_TM`: shape `(n_periods, 2, 12, 2)` float64
