# Paper 3 · Wave 5 revision log

**When can two-dimensional magnetotellurics resolve a conductive bridge?**  
*Physics of the Earth and Planetary Interiors* · Research Paper · Hanlin Wu

**Result.** The revised Umatilla inversions removed both objective-ordering violations in the selected solutions. They did not produce an adequate field fit. Mesh refinement changed individual three-dimensional miss rates but did not change the scenario ordering or the pass/fail conclusions.

This record follows §§II–VI (二–六) of `wave5_work/WAVE5_TASK_SPEC.txt`. Page references below distinguish the archived Wave 4 PDFs from the Wave 5 **working builds**, not a released package. The calculations and builds were checked as inputs to this document set. No Wave 4 data or manuscript sources were edited in preparing these five documents.

## Page and product crosswalk

| Item | Wave 4 | Wave 5 working build | Evidence |
|---|---|---|---|
| Title and abstract | Main p. 1 | Main p. 1 | `Submission_fields.txt` |
| Blind 3-D transfer, §4.5 | Main p. 19 | Main p. 18 | Table S18; Fig. 12c |
| Umatilla, §4.9 | Main pp. 22–23 | Main pp. 20–22 | Table 4, p. 23 → p. 22; `table4_wave5.tex` |
| Field and blind comparisons | Fig. 12, main p. 24 | Fig. 12, main p. 23 | `plot_fig12_wave5.py` → `MT-connectivity-GJI/figures/fig12.pdf` |
| Discussion and conclusions | Main pp. 23–26 | Main pp. 24–25 | Separability, adequacy and physical interpretation |
| Field methods and forward check, §S13 | Text S1 pp. 38–43 | Text S1 pp. 39–46 | Table S14, p. 43 → p. 45; `tableS14_wave5.tex` |
| Blind transfer, §S14 | Text S1 pp. 44–48 | Text S1 pp. 46–51 | Base Tables S15/S16 retained; fine comparison below |
| Multi-start convergence and inversion stability | Not tabulated | Table S17, Text S1 pp. 52–54 | `tableS17_multistart.tex` |
| Mesh sensitivity of three-dimensional blind tests | No fine S1–S4 comparison | Table S18, Text S1 p. 55 | `tableS18_3d_mesh_sensitivity.tex` |

Paths are relative to the project root. Wave 4 PDFs are in `wave4_baseline_release/`. The 29-page main and 59-page Text S1 working builds are `wave5_work/tmp_build_main/manuscript.pdf` and `wave5_work/tmp_build_supp/validation.pdf`. Runners and integration scripts are in `wave5_work/shards/`; table fragments and `wave5_key_numbers.json` are in its `generated_tables/` directory. Data filenames below refer to `MT-connectivity-GJI/data/`. Recheck pagination after the release build.

## II (二) · Umatilla inversion audit

### II.1 — What prompted the check

In Wave 4 the free L2 fits for reported errors and the 5% and 10% floors each exhausted 60 steps. At the 10% floor, the connected fit had a lower regularized objective than the free fit by 14.241987 (L2) and 0.497033 (IRLS). The free feasible set includes the constrained solutions. Compare **J within a fixed error model and penalty**, not WRMS across penalties.

### II.2 — Five requested actions

1. **Lock the observations and target.** The four field drivers read `umatilla_profile_models.npz`: eight stations, 150 valid site–period pairs and 600 real scalar data. They retain the data mask, grids, uncertainties, weights, regularization and physical bounds. The archived `roi`, `anchors`, `link` and `barrier` masks contain 39, 2, 13 and 3 cells. Neither the new fit nor its audit reselects a target from the new free image. The original `field_profile_demo.py` routines `fit_all()`, `target()` and `audit()` remain the Wave 4 reference; the new drivers and verifier use the archived masks directly.
2. **Extend and retain histories.** `run_uma_reported.py` and `run_uma_5pct.py` cover both penalties; `run_uma_10pct_L2.py` and `run_uma_10pct_IRLS.py` complete the six groups. They call `invert()` with a 240-step ceiling instead of 60. Capacity rose from 61 to 241 states including the initial state. All 72 histories survived readback; the longest used 89 states (88 accepted steps).
3. **Use four free starts per group.** H is a 100 Ω m half-space. F₀, C₀ and D₀ are the archived free, connected and disconnected models. Release path constraints first; only `physical_bounds(engine)` applies to the free searches. Apply `bounds_for()` for both refits from each free endpoint: 6 groups × 4 starts × 3 branches = 72 trajectories, not 72 independent field observations.
4. **Select and test nested objectives.** Retain the feasible free endpoint with the smallest J and its own two refits, not unrelated best residuals. Define G = J(F) − min[J(C), J(D)]; require G ≤ 10⁻⁶. Selected groups passing: 4/6 → 6/6. All six new G values are strictly negative. No release-and-refit round was triggered. Three unselected 10% triples still have G > 0; see the handover. This is not proof of global optimality.
5. **Recompute the decisions.** `gate_metrics()` applies the original absolute screen first: the free fit and at least one constrained fit must be adequate. For 600 data the WRMS limit is 1.089941. Minimum selected WRMS: 3.3379 → 3.3378. All 18 selected fits failed, so all six decisions remain `abstain_absolute_misfit`. Gate 2, the relative separation test, was never reached. The separate doubled-resolution replay used the *new* fixed models; it did not replace reinversion.

### II.3 — Tables, figure and acceptance evidence

**Table 4.** F/C/D = free/connected/disconnected. WRMS is the weighted root-mean-square residual. ΔW = WRMS(D) − WRMS(C), calculated before rounding; negative values favour D in relative residual only. IRLS denotes the `L1_IRLS` penalty.

| Errors / penalty | Wave 4 WRMS F / C / D | Wave 5 WRMS F / C / D | ΔW, Wave 4 → 5 |
|---|---|---|---|
| Reported / L2 | 53.1131 / 53.5111 / 53.1256 | 53.1099 / 53.5107 / 53.1251 | −0.385430 → −0.385614 |
| Reported / IRLS | 52.5690 / 52.9681 / 52.5560 | 52.5691 / 52.9680 / 52.5560 | −0.412010 → −0.411976 |
| 5% / L2 | 6.2726 / 6.2744 / 6.2632 | 6.2548 / 6.2702 / 6.2614 | −0.011240 → −0.008818 |
| 5% / IRLS | 6.2192 / 6.2214 / 6.2194 | 6.2180 / 6.2210 / 6.2166 | −0.001937 → −0.004363 |
| 10% / L2 | 3.3688 / 3.3672 / 3.3620 | 3.3580 / 3.3657 / 3.3617 | −0.005239 → −0.003923 |
| 10% / IRLS | 3.3381 / 3.3379 / 3.3411 | 3.3378 / 3.3379 / 3.3411 | +0.003151 → +0.003241 |

**Tables S14 and S17.** The step comparison is for each selected free run, not cumulative work across starts. ΔW′ uses the doubled forward resolution in Table S14. Table S17 records settings, start, constraint, steps, stop code, final projected gradient, J, WRMS and each matched contrast and verdict.

| Errors / penalty | Winning start | Free steps, 4 → 5 | G, Wave 4 → 5 | ΔW′, Wave 4 → 5 |
|---|---|---|---|---|
| Reported / L2 | F₀ | 60 → 5 | −55.837963 → −55.928701 | −0.397169 → −0.395738 |
| Reported / IRLS | F₀ | 54 → 2 | −108.978865 → −108.942245 | −0.444787 → −0.445587 |
| 5% / L2 | D₀ | 60 → 22 | −12.801390 → −16.163186 | −0.010990 → −0.009200 |
| 5% / IRLS | D₀ | 36 → 12 | −4.780298 → −9.467862 | −0.002241 → −0.004675 |
| 10% / L2 | D₀ | 60 → 7 | +14.241987 → −14.745954 | −0.005160 → −0.004090 |
| 10% / IRLS | C₀ | 33 → 3 | +0.497033 → −0.077997 | +0.002995 → +0.003069 |

- **Stops:** 3/18 Wave 4 fits hit the old limit. In Wave 5, 0/72 reached 240, 0/72 met `pg < 1e-5` and 72/72 stopped on `stable_objective_and_wrms`. A plateau is not stationarity.
- **Sign check:** at the 10% floor all four starts give negative ΔW for L2 (−0.004164 to −0.003854) and positive ΔW for IRLS (+0.003093 to +0.003285). The sign reversal therefore remains reportable as a penalty-dependent comparison, never as an accepted path.
- **Fig. 12a,b:** 5% L2 connected/disconnected WRMS changes from 6.2744/6.2632 to 6.2702/6.2614. The new panels display 6.270/6.261 and ABSTAIN. Panel c shows balanced forced error, withholding and wrong reports per draw, not conditional bridge misses. Panels d,e separate catalogue and pair error, then the three screening denominators.
- **Traceability:** `umatilla_profile_demo.csv` and the original model archive → `wave5_umatilla_profile_demo.csv`, `wave5_umatilla_multistart.csv`, `wave5_umatilla_profile_models.npz` and `wave5_umatilla_summary.json`. `merge_wave5.py` checks the six groups, replays the selections and produces the tables. `verify_wave5.py --data-only` independently replayed the 72 final models; maximum absolute WRMS discrepancy was 7.11 × 10⁻¹⁵.

## III (三) · Three-dimensional mesh sensitivity

1. **Change the mesh only.** `run_fine3d_part1.py` and `run_fine3d_part2.py` reuse the `wave4_3d_blind.py` design. At H/z_t = 1, H = z_t = 10 km, so full strike length is 20 km. The fine grid bisects the base cells (m = 2 → 4). Material interfaces, centre and offset lines, 12 receivers, five periods (1–10 s), two excitations, noise, independent 2-D templates and thresholds are fixed.
2. **Compute both truths.** Instead of the suggested 30 bridge-only solves, six distinct models × five periods × two excitations give 60 solves (36 + 24). M000 and M013 also supply the offset line. The comparison includes false bridges, balanced errors and screening probabilities, not just misses. `wave4_3d_blind.csv` and the centred reference in `wave4_3d_summary.json` supply the base values. `merge_wave5.py` joins and scores the two shards as `wave5_3d_fine_h1.csv`, `wave5_3d_fine_h1.json` and `wave5_3d_fine_h1.npz`.
3. **Retain both grids.** Table S18 compares forced misses conditional on a true bridge, before screening. Differences are 100 × (fine − base) from unrounded probabilities, in percentage points (pp). The centred reference is the earlier sensitivity check, not a fifth ranked scenario.

| Joint TE+TM case | Open / bridge | Base | Fine | Δ pp | Rank | Criteria |
|---|---|---:|---:|---:|---|---|
| S1 · 1 Ω m roof | M000 / M001 | 13.51% | 20.23% | +6.71 | 1 → 1 | Fail → fail |
| S2 · 3 Ω m basal | M049 / M062 | 58.78% | 66.04% | +7.25 | 2 → 2 | Fail → fail |
| S3 · line at y = H/2 | M000 / M013 | 89.94% | 93.03% | +3.10 | 3 → 3 | Fail → fail |
| S4 · weak seam | M047 / M013 | 99.98% | 99.99% | +0.01 | 4 → 4 | Fail → fail |
| Centred control | M000 / M013 | 46.81% | 54.85% | +8.04 | Not ranked | Fail → fail |

S1–S4 retain their joint order, but miss rates rise by **+0.01 to +7.25 pp**. Each truth must have forced error ≤5% and withholding ≤10% to pass. None of the 13 comparisons (four scenarios × three modes plus one joint control) passed on either grid. TM-only S1 changes by +12.02 pp. Joint S2 error *conditional on issue* rises by +20.69 pp at vanishingly small issuance probabilities. These are mesh sensitivities, not universal strike thresholds or evidence of grid convergence.

## IV (四) · Scientific scope and numerical conventions

The preferred original title is retained. The revised discussion asks separately whether data can distinguish the models and whether any candidate fits the observations. The following Wave 4 findings were **retained**, not recast as new field performance. The anchors in the brief are main pp. 3, 11–12, 16 and 20–23.

| Requirement | Wave 5 treatment and location |
|---|---|
| IV.1 · 48 sections | TM alone: minimax error **at least 28.31%** (pair lower bound); joint TE+TM: **about 4.57%**. These are conditional synthetic worst-case risks, not accuracy on the observed survey. Main pp. 1, 7–8; Fig. 12d. |
| IV.2 · Catalogue versus pair | For all 147 sections the joint lower bound is **47.39%**. The M143 seam–M111 basal bridge alone gives **46.90%**, or **46.88%** with the tipper. The 3-D S4 pair is different. Main pp. 9, 11, 19–20; Fig. 4, Table 3 and Text S1 §S10. |
| IV.3 · Reference out-of-library seams | 32 seams × 2,048 draws = 65,536; 14,691 issued. Withheld: 50,845/65,536 = **77.58%**. False connections: 5,185/65,536 = **7.91%** of all draws; 5,185/14,691 = **35.29%** of issued labels. Main p. 12 and Fig. 12e; `robust_offgrid_models.csv`. |
| IV.4 · Forced-gap score only | AUC **0.5275** (211/400) and **0.5053** (192/380 after dropping shared-noise comparisons) apply to the change in misfit when forcing a gap, not to inversion performance generally. Kept in results on main p. 15 and Text S1 §S11; removed from front matter. See `wave4_auc_unpaired.csv`. |
| IV.5 · Physical scope | Synthetic path: resistivity below 10 Ω m at 10–15 km. Field anchors: 3.4–4.5 km, chosen on the same Umatilla profile. There is no independent connectivity truth. Abstention neither verifies a geological label nor proves absence of a bridge; electrical continuity does not establish fluid transport. Main §§4.9, 5 and cover letter. |

**Structure.** The working main text keeps minimax bounds, the seam counterexample, conventional inversion, finite strike and the field decision. §§3.4–3.5 and 4.6 shorten secondary classifier, Bayes and period-recovery material. Text S1 §§S3–S5, S7–S9 retain the supporting sweeps and derivations. Discussion §§5.1–5.2 separate candidate discrimination, absolute fit and physical interpretation. No additional classifier or unrelated parameter sweep is presented as a Wave 5 experiment.

## V (五) · Abstract

The submission abstract follows the revised main abstract, not the Wave 4 suggestion verbatim. It retains the minimax and weak-seam comparison, reports the four-scenario mesh range separately from the centred control, and replaces “three unconstrained smooth inversions reached the iteration limit” with the 72-trajectory outcome. The count of 18 failed selected fits is retained because the new residuals confirm it. The closing criterion is an adequate fit plus evidence against credible gaps, with withholding and error among issued labels reported separately.

## VI (六) · Delivery status

| Requirement | Verified at this stage | Remaining release action |
|---|---|---|
| VI.1 · Main and Text S1 | Working PDFs and table locations above; this point-by-point record. | Build again from the final source bundle and confirm pagination and references. |
| VI.2 · Computations | Six runner scripts, raw JSON/NPZ pairs, merged CSV/NPZ/JSON, Tables 4/S14/S17/S18 and Fig. 12 are traceable. Handover gives versions, commands, timings and SHA-256 values. | Include the required baseline dependencies and numerical logs in the reproducibility package. |
| VI.3 · Submission | `Cover_letter.txt`, `Highlights.txt` and `Submission_fields.txt` share the verified results; the abstract and metadata were checked against the manuscript and declarations. | Author approval, including the exact AI statement. |
| VI.4 · Consistency and packaging | Checked dispositions, rates, denominators, figure hashes, bullet lengths and declaration bytes. The archived Wave 4 main PDF and 133 CSV/NPZ inputs passed baseline verification. The integrated source-language check still flags adjacent clauses in the manuscript; the three ratios are correct. See the handover for the outstanding check. | Generate a release manifest, extract both new archives to a clean directory and verify the extracted files. The existing Wave 4 ZIPs are not Wave 5 delivery evidence. |
| VI.5 · Handover | `HANDOVER_NOTES_WAVE5.md` separates verified work, numerical limitations, changes, pending tasks and author checks. | Confirm authorship, acknowledgements and actual tool use before Editorial Manager upload. |
