# Testing conductive connectivity in two-dimensional magnetotelluric inversion: Resolution limits and a field example

**Data S1 · Hanlin Wu · Jilin University**  
Correspondence: wuhl2325@mails.jlu.edu.cn

This benchmark asks whether magnetotelluric observations resolve a connected path below 10 Ω m, not just the presence of two conductors. It contains synthetic responses, statistical tests, smooth, sharp and gap-constrained inversions, finite-strike receiver tables and the sources of the paper and Text S1. Umatilla supplies both uncertainty profiles for a synthetic design test and observed impedances for a separate field test. It supplies no geological connectivity label.

## Check the archive

Unpack into a new directory. From the directory containing this file, use Python 3.12 or 3.13 with the packages pinned in [requirements.txt](requirements.txt):

```sh
python -m pip install -r requirements.txt
python -B reproduce.py verify
```

After installation the default check runs offline, without a field solve, inversion or network fit. It tests geometry, decision rules, EDI data, references, figure coverage, Wave 4 controls, and Wave 5 stored trajectories, 3-D mesh tables, Figure 12, Highlights, and LaTeX source checks (`wave5/verify_wave5.py --stored-only`). Keep assertions enabled. Success means all checks finish and the exit status is zero. Where available, run `sha256sum -c MANIFEST.sha256` before rebuilding to check every other file in this distribution.

## Reading the results

- **Risk bounds.** For independent errors and 17 periods on the fine grid, compare `data/bounds.csv` (pairwise lower bounds and linear rules) with `data/audit_core_rule.csv` (the sharper nonlinear 48-model bound). The two bounds answer different questions.
- **Images.** Compare the true label, weighted root-mean-square residual (WRMS), path threshold and screened decision in `data/smooth_summary.csv`. M143 and M111 use the same noise draw. The path test uses four-neighbour cell connectivity, not interpolated colours. See [the inversion figure](figures/fig_smooth_inv.pdf).
- **Finite strike.** Select grid `fine`, mode `Joint` and templates `2D` in `data/strike_summary.csv`. Compare errors conditional on a true bridge with rejection based on profile fit. Aspect is strike half-length divided by the 10 km depth to the conductor top. The infinite-strike control is marked `inf`. See [the strike figure](figures/fig_strike_sweep.pdf).
- **Unseen models.** Distinguish the [32 exploratory triplets](offgrid_plan.md) from the [64 independent confirmation triplets](confirmation_plan.md). The paired cover comparison is in `data/confirm_summary.csv`, with environment `both`, group `balanced` and metric `error`.

## Reading Figure 9 and Table 4

[Figure 9](figures/fig_tipper_constrained.pdf) separates three questions: how much a magnetic channel adds, whether a gap penalty distinguishes two truths, and whether the result requires mirror symmetry.

| Test | Where to look | Interpretation |
| --- | --- | --- |
| Tipper | `data/tipper_bounds.csv`, `tipper_summary.json`, `tipper_validation.csv` | On the fine grid, select `core`, `any`, `iid` and `sigma_T=0.02`. The joint minimax risk changes from 4.57% to 4.55%. The tipper-only **lower bound** is 49.87%. For M143/M111 the **pair** error changes from 46.90% to 46.88%. |
| Paired images | `data/inversion_ensemble_20seeds.csv`, `inversion_ensemble_summary.csv` | Seeds 18–37 pair M143 (open) with M111 (bridge). The 40 observations give 120 fits. Smooth and sharp images call 9 and 7 bridges per truth, respectively. The screen withholds all 40 labels; it does not resolve the pair. |
| Resistive gap | `data/inversion_l1_constrained_demo.npz` | Subtract free L2 misfit from the fit with a 100 Ω m lower bound in the gap, at the same regularization weight. For either score the constrained gap-locking misfit test gives AUC 0.5275 overall and 0.5053 across different seeds. The best in-sample threshold errs on 18/40; 38/40 scores lie in the intersection of the empirical ranges. |
| Asymmetry | `data/asymmetric_bounds.csv`, `asymmetric_summary.json` | All 32 rows use the verified base grid (`coarse`). A1 changes depths, A2 changes widths and offsets the gap, and A3 dips the link. Pooled joint minimax bounds are 2.13–2.63% for 18 host-gap/bridge sections and 41.15–44.82% with six seams. No asymmetric fine-grid estimate is reported. |

The complex transfer in `data/tipper_responses.npz` has axes model × period × station. Its `y` array adds real and imaginary channels. In the transfer convention the stored magnetic channel `Hy` is across strike (the profile coordinate in the paper); `Tzy = Hz / Hy`. The 2-D tipper belongs to TE. The archive contains 147 fine-grid responses and separate base-grid controls. All 56 validation checks passed. With unknown cover and static-shift standard deviation 0.2, compare **base grid to base grid**: 7.62% joint versus 7.60% with the tipper. The CSV stores probabilities as fractions and gains in percentage points.

For each seed, the image archive stores `log_models_<seed>` and `predictions_<seed>` in case × method order. The full-section resistivity arrays and observation field describe seed 18. The summary repeats pooled score statistics on both rows; do not add them. See Text S1, Sections S10–S12 for the notation, checks and complete tables.

### Check the controls without solving for fields

```sh
python -B verify_controls.py
python -B plot_fig11.py --check
```

The first command checks the stored magnetic fields, distance and risk calculations, image paths, prediction residuals, screening, score distributions and asymmetric bounds. The second renders Figure 11 in memory. Omit `--check` to write the vector PDF. Neither command refits a model.

The separate generators are `tipper_analysis.py`, `inversion_ensemble.py` and `asymmetric_test.py`. They are not required for plotting or verification. To reproduce the published asymmetric experiment in a separate working copy, its grid option is `--coarse-only`. The inversion generator expects all three ensemble outputs to be absent for a new run. The tipper generator's `--reuse` option requires the exact generating source bytes. Two public pilot modules have English comments and docstrings in place of the original text; the stored generation hashes were retained. The read-only verifier recognizes the two exact translation hashes. Use this verifier for the distributed archive rather than `--reuse`.

## Reading Figures 12–13, Table 5, and Tables S17–S18 (Wave 5)

[Figure 12](figures/fig12.pdf) compares observed fits with two synthetic tests, and [Figure 13](figures/fig_umatilla_residuals.pdf) maps station-by-period standardized residuals for the lowest-misfit selected Umatilla fit (`10% floor, L1/IRLS free, WRMS = 3.3378`). For read-only verification of both the preserved Wave 4 baseline and the Wave 5 multi-start / fine-grid results, run these commands from the package root:

```sh
python -B reproduce.py verify
python -B wave5/verify_wave5.py --data-only --stored-only
python -B wave5/plot_fig12_wave5.py --check
python -B plot_umatilla_residuals.py
```

Omit `--data-only` to also verify Figure 12, `Highlights.txt`, and the LaTeX sources (`manuscript.tex` and `validation.tex`). Omit `--stored-only` to recompute the forward responses of all 72 terminal Umatilla models on the inversion grid without re-running the inversions.

### Observed impedances: multi-start convergence and abstention

[Table 4 data](data/wave5_umatilla_profile_demo.csv) and the full 72-trajectory [multi-start archive](data/wave5_umatilla_multistart.csv) give six comparisons (reported, 5%, and 10% error floors × L2 and L1-IRLS penalties), each evaluated from four starting models (100 Ω m half-space, Wave 4 free, released Wave 4 connected, and released Wave 4 disconnected) with a 240-step ceiling and the target window locked from the preserved Wave 4 NPZ (`data/umatilla_profile_models.npz`). The **USGS Umatilla** profile has eight stations over 8.13 km, 150 retained station–period pairs, 600 scalar observations and median absolute phase-tensor skew 4.08°. The [Wave 5 model archive](data/wave5_umatilla_profile_models.npz) and [summary](data/wave5_umatilla_summary.json) store all selected fits, untruncated traces (up to 89 rows), locked masks, and provenance.

All 72 trajectories stopped when both the regularized objective and WRMS stabilized (`stable_objective_and_wrms`; 0/72 hit the 240-step cap; 0/72 reached projected-gradient stationarity `< 1e-5`). In all six groups the selected minimum-$J$ free fit has a lower regularized objective than either constrained refit, resolving both Wave 4 10%-floor objective inversions (Table S17). At the 10% floor, disconnected minus connected WRMS is −0.003923 for L2 and +0.003241 for IRLS; the opposite signs persist across all four starts and under doubled-resolution forward replay (−0.004090 and +0.003069). All 18 selected fits still exceed the Gate 1 absolute WRMS limit of 1.089941 (range 3.3378–53.5107), so Gate 2 is never reached and all six verdicts remain **ABSTAIN** (`abstain_absolute_misfit`). Text S1, Section S13 explains why this is a diagnostic fit check rather than geological ground-truth validation. The original Wave 4 tables (`data/umatilla_profile_demo.csv`, `data/umatilla_profile_models.npz`) remain preserved unmodified alongside the Wave 5 products.

### Blind 3-D transfer, mesh sensitivity at H/z_t = 1, and error denominators

- [Four base-grid scenarios](data/wave4_3d_blind.csv) and [fine-grid H/z_t = 1 audit](data/wave5_3d_fine_h1.csv) (60 fine-grid `m = 4` solves across all six models, five periods, and both polarizations; maximum GMRES residual `9.75 × 10⁻⁹`; 480 archived centred-control scalars matched to `0 σ`): at H/z_t = 1, joint bridge-conditional miss rates shift from base to fine grid as S1 13.51% → 20.23% (+6.71 pp), S2 58.78% → 66.04% (+7.25 pp), S3 89.94% → 93.03% (+3.10 pp), and S4 99.98% → 99.99% (+0.01 pp), with the separate centred M000/M013 control shifting 46.81% → 54.85% (+8.04 pp). The scenario ranking (S1 < S2 < S3 < S4) and all operational failure outcomes remain unchanged (Table S18). The [fine-grid summary](data/wave5_3d_fine_h1.json) and raw shards (`wave5/shards/`) store full solver diagnostics and offset-tensor checks.
- At H/z_t = 4 on the base grid, the S3 line at y = H/2 withholds 30.32% versus 6.57% centrally. S4 issues a wrong label on 17.27% of all draws, or 18.43% of those receiving a label. The [Wave 4 3-D summary](data/wave4_3d_summary.json) separates centred and invariant-edge controls from `inf` self-comparisons. See Text S1, Section S14.
- [Screened weak gaps](data/robust_offgrid_models.csv): choose `background=0`, `role=weak_gap` and `rule=screened`. The 32 seams each have 2048 draws; 50,845/65,536 are withheld (77.58%). The same 5,185 false connections give **7.91% of all draws** and **35.29% of 14,691 issued labels**. The closest whitened distance to any catalogue mean is 0.2918, outside the calibration radius 0.10. Neither fraction is the 4.57% forced minimax risk for the 48-model core, the 47.39% lower bound for all 147 models, or the 46.90% optimal M143–M111 pair error.
- [Gap-test AUC](data/wave4_auc_unpaired.csv): the constrained minus free L2 misfit ranks a bridge higher on 19/20 matched draws. Of 211 wins in 400 comparisons, removing that diagonal leaves 192/380 = 0.5053 (exact within-seed swap p = 0.500; paired seed-block 95% interval 0.5000–0.5219). The 380 comparisons share scores, not 380 independent experiments. See Text S1, Section S11.

The numerical generators (`field_profile_demo.py`, `wave4_3d_blind.py`, and the Wave 5 shard runners in `wave5/`) are supplied for separate computation in a working copy. The verification and plotting commands above read the saved products and do not execute any generator. [Pilot provenance](pilot/PILOT_PROVENANCE.md) explains the generation and distribution hashes, including the source hashes in the field summary. The [patch](pilot/pilot_comments_diff.patch) and [machine-readable report](pilot/pilot_reconciliation_report.json) allow exact reconstruction of both pilot byte streams without running the forward codes.

## Layout and units

The 147 sections in `data/models.csv` form three 49-section resistivity groups. The first 16 members of each group form the 48-section core. A further 96 sections test intermediate resistivities. In the TE and TM libraries, the axes of `y` are model, period, signed station and channel. The two channels are natural log apparent resistivity (Ω m before taking logs) and phase (degrees); nominal independent standard deviations are 0.05 and 1.5°. Periods are in seconds, distances in kilometres and probabilities in fractions unless labelled otherwise.

- `data/te*.npz`, `tm*.npz` and `interp_*.npz` contain responses and grid checks. A NaN in the sparse TM `direct_error` diagnostic means a direct comparison was not run, not a missing response.
- `data/mlp_*.npz` and `robust_frozen.npz` store weights and calibration. The three `shift_*.csv` matrices have a commented first line.
- `data/smooth_*.npz` store log-resistivity images, edges, truth means, observations and predictions. Each response has 2 modes × 17 periods × 12 sites × 2 channels. The companion CSVs record iteration histories, derivative checks and sensitivity.
- The reference strike tables separate primary-field corrections, station responses, solver diagnostics and conditional risks. A blank conditional error means that the probability of issuing a label is too small for a stable ratio.
- [Source attribution](data/source/README.md) documents the EDI archive. The earlier small benchmarks are in `pilot/`. All fifteen vector figures (13 in the paper and two in Text S1) are in `figures/`.

## Rebuilding in a working copy

Append one of these stages to `python -B reproduce.py`:

| Stage | Result |
| --- | --- |
| `paper` | Regenerate references; compile both documents with Tectonic on PATH into `output/pdf/`. |
| `verify --replay` | Also predict the three saved images again, without refitting. |
| `verify --modal` | Also repeat the independent 576-mode TM benchmark. |
| `analysis` | Recompute analyses and figures using saved forward results and weights. Add `--retrain` to refit the networks. |
| `extensions` | Rerun finite-strike modelling, smooth inversions and sensitivity checks. |
| `full --pilot` | Rebuild earlier benchmarks, forward libraries, statistical analyses and extensions. |

The last three stages overwrite outputs. Full and extension runs require substantial memory: the largest strike systems exceed one million unknowns, with up to five simultaneous strike workers. Run individual scripts with fewer workers on smaller machines. The driver limits OpenMP, OpenBLAS, MKL and Numba to one thread per process and fixes the source date epoch to zero. Results can vary slightly with hardware and numerical libraries.

The network seeds are 214, 567 and 978; the selective calibration seed is 275021. The off-grid design uses Sobol seed 20261213 and noise seed 91301. Independent confirmation uses design seed 281123 and noise seed 60821. Seed 18 supplies the illustrative smooth-inversion noise and is the first of the 20 paired seeds.

Figures 11 and 12 use only archived results. The separate profile and blind-transfer generators are not invoked by these stages. The earlier panels use `figures.py` and `extension_figures.py`. The smooth and strike analyses call `upgrade_figures.py`. For typesetting alone, run `tectonic manuscript.tex` and `tectonic validation.tex` separately from the source root. The reference lists are included. First use may require a TeX bundle download.

## Citation and rights

Use [CITATION.cff](CITATION.cff) to cite the software and data archive (published v1.0.1 Zenodo DOI: `https://doi.org/10.5281/zenodo.25200455`; GitHub: `https://github.com/wdbndjdj/MT-connectivity-resolvability`). Cite the accompanying paper and, for the EDI records, the [USGS data release](https://doi.org/10.5066/P9DQJTL9). The author's code is under the [MIT License](LICENSE). The bundled line-numbering package retains its [own licence](LICENSE-lineno.txt); the EDI records retain their [source terms](data/source/README.md). The software licence does not assign rights in the article or third-party works.

## Use of generative AI

During the preparation of this work the author used generative AI tools solely to improve the readability and language of the manuscript. After using these tools, the author reviewed and edited the content as needed and takes full responsibility for the content of the published article.
