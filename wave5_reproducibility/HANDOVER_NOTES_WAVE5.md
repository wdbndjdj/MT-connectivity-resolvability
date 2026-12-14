# Wave 5 handover · Paper 3 · PEPI

**Decision for the editor and author:** withhold a connectivity interpretation at Umatilla under the tested assumptions. The selected solutions now pass the objective-ordering check, not the absolute fit test. The fine grid changes the size of the 3-D errors, not the ranking or the failure outcomes. No submission or final archive certification is implied.

## 1. Completed and verified

- **Field:** 72 archived trajectories, 18 selected fits, six decisions. The original observations, grid, error arrays, common mask and all four target masks match the Wave 4 NPZ. All 1,585 accepted updates plus 72 initial states are retained. Use states 0 through `steps`, not the zero padding in the 72 × 241 × 9 array. Identify a raw run by its shard and `npz_key`; run names can repeat.
- **Independent replay:** `python -B wave5_work/shards/verify_wave5.py --data-only` exited 0 in **221.236 s** during this document check. It verified the Wave 4 main PDF and 133 baseline CSV/NPZ files, the stored field and mesh results, and recomputed the forward responses for all 72 final field models. Maximum absolute channel difference: 0.0; maximum absolute WRMS difference: 7.105427357601002 × 10⁻¹⁵. This was not a second optimization or a fresh 3-D solve.
- **3-D:** 60 distinct fine solves, 52–216 iterations; maximum solver residual 9.754991900168043 × 10⁻⁹. The two centred-reference checks compared 288 + 192 = 480 scalar responses with the archive; maximum absolute difference 0.0σ. The seven merged field/mesh data files, four table fragments, key numbers, Fig. 12 and preview are identified by hash below.
- **Publication checks:** Fig. 12 has 12 fine-grid markers and the selected 5% L2 fits. The working page map and numerical changes are in `WAVE5_REVISION_LOG.md`. All five documents are free of unresolved template markers. The five highlights are reproduced in the form: lengths **82/78/82/82/81** with `- ` and **80/76/80/80/79** without, limit 85. The AI paragraph matches both `declarations.tex` and the Wave 4 form byte for byte (287 bytes; SHA-256 `e85a4be7e6c4ee029ae74a062cd8874bc00e18732a34cf60ebdad90108afefa8`). Textual identity is not author certification.

### Environment and commands

Recorded in all six JSON files and confirmed locally: **Python 3.13.12 · NumPy 2.4.6 · SciPy 1.17.1**. Merged provenance: `Windows-11-10.0.26300-SP0`, three workers, one math-library thread per worker. Umatilla uses worker threads within the forward calculations; fine-grid jobs parallelize over periods. The independent verifier uses four threads for the fresh forward replay.

The local plotting environment has **Matplotlib 3.10.9** and **Pillow 12.2.0** (installed versions, not reported by the six solvers). The older `MT-connectivity-GJI/requirements.txt` pins NumPy 2.3.5, SciPy 1.16.3 and Matplotlib 3.10.8; it is not a Wave 5 lockfile. Capture the verified environment for release.

From the project root (the directory containing `MT-connectivity-GJI/`, `wave4_baseline_release/` and `wave5_work/`), the six recorded runner commands, in shard order, are:

```text
python -B wave5_work/shards/run_uma_reported.py
python -B wave5_work/shards/run_uma_5pct.py
python -B wave5_work/shards/run_uma_10pct_L2.py
python -B wave5_work/shards/run_uma_10pct_IRLS.py
python -B wave5_work/shards/run_fine3d_part1.py
python -B wave5_work/shards/run_fine3d_part2.py
```

For a full recomputation, use a separate clean copy with the original inputs and no conflicting derived files. For each `run_NAME.py`, retain the resulting `NAME.json` and `NAME.npz` together under `wave5_work/shards/`. Do not replace the preserved Wave 4 inputs. The merge needs the archived PDF and `wave4_baseline_release/github_repo/data/` as well as the working data directory. Do not substitute release files for hash-pinned working inputs.

The following are **reproduction commands**, not a claim that this document pass rebuilt the release. The merge writes the Wave 5 data, renders Fig. 12 via `plot_fig12_wave5.py` and generates the tables. The last command requires the integrated manuscript and supplement.

```text
python -B wave5_work/shards/merge_wave5.py
python -B wave5_work/shards/plot_fig12_wave5.py --check
python -B wave5_work/shards/verify_wave5.py --highlights wave5_work/final_docs/Highlights.txt
```

### Recorded runtimes

“Task sum” totals every `runs[].runtime_s` or `solves[].seconds` in the named shard. “Elapsed” is the execution wrapper's successful command duration, not a sum of task times. Jobs overlap and the wrapper also covers checks and output. The last column is the local log index and one-based completion line in `wave5_work/logs/agentN_stderr.txt`. These are mixed execution transcripts, not public solver-only logs.

| Shard | Runs or solves | Task sum (s) | Elapsed (s) | N:line |
|---|---:|---:|---:|---|
| uma_reported | 24 | 4759.0605980 | 5049.501 | 1:1660 |
| uma_5pct | 24 | 6211.3369873 | 6489.959 | 2:1747 |
| uma_10pct_L2 | 12 | 3646.4946325 | 3925.929 | 3:1740 |
| uma_10pct_IRLS | 12 | 2321.2941890 | 2466.527 | 4:2048 |
| fine3d_part1 | 36 | 238.6297172 | 90.538 | 5:1228 |
| fine3d_part2 | 24 | 117.1235182 | 53.866 | 6:1411 |

Field task sum: **16,938.1864068 s**. Mesh task sum: **355.7532354 s**. Neither is total project wall time. A new run changes timing metadata and therefore may change JSON hashes.

## 2. Stopping criteria and unresolved stationarity

The field drivers retained the original λ = 4, smoothed penalty ε = 0.05 and 10⁻⁵ change and projected-gradient thresholds. They changed the ceiling from 60 to 240 and compared starts at fixed weights. The reported, 5%/1.43° and 10%/2.86° error models were each tested with L2 and L1 via IRLS.

| Recorded exit | Count | Meaning |
|---|---:|---|
| `iteration_limit` | 0/72 | No trajectory reached 240 steps; the maximum was 88. |
| `stationary` | 0/72 | None met `pg < 1e-5`. Final projected gradients ranged from 0.053468 to 8.206865. |
| `stable_objective_and_wrms` | 72/72 | Two consecutive accepted steps had both relative J decrease and absolute relative WRMS change below 10⁻⁵. |

**No group met the projected-gradient stationarity criterion.** Small changes need not imply small gradients. Passing the nested-objective check is necessary, not a certificate of a global optimum. No extra release loop was called for by the selected results.

### Two non-selected 10pct L1_IRLS starts

Let G = J(free) − min[J(connected), J(disconnected)] for the same start. Positive G means its unconstrained endpoint did worse than a constrained refit. The two final free updates are shown in chronological order. The last two columns give changes **in units of 10⁻⁶**; each is below 10 in these units.

| Start | Steps | G | Final pg | Damping τ, last two | Relative J decrease ×10⁶ | Absolute relative WRMS change ×10⁶ |
|---|---:|---:|---:|---|---|---|
| halfspace_100 | 56 | +12.622689 | 2.045682 | 82.32936894 / 32.93174758 | 2.838544 / 3.611454 | 2.585199 / 5.203231 |
| wave4_disconn_unconstrained | 10 | +0.534219 | 3.724615 | 41.47200000 / 16.58880000 | 5.849519 / 4.303234 | 7.396750 / 9.796239 |

Source: `wave5_work/shards/uma_10pct_IRLS.json` (group notes) and the matching NPZ `free_halfspace_100__trace` and `free_wave4_disconn_unconstrained__trace`. The final row is a terminal state; τ belongs to the update leaving the preceding row. Damping acts on increments, not the reported J. The records show how the stopping rule was met, not that damping caused premature stopping. A third non-selected triple, **10pct L2 / halfspace_100**, also had G = +7.436066. Do not generalize the 6/6 result to all 24 starting triples or select by minimum WRMS.

## 3. Three-dimensional mesh sensitivity

Tested only at **H/z_t = 1** (10 km half-length; 20 km total). The nested fine grid has 72 × 46 × 94 cells. Six models, five periods (1, 1.778279, 3.162278, 5.623413 and 10 s) and two excitations cover both true bridges and alternatives. The physical interfaces, receivers, centre and offset lines, error scales (0.05 in log apparent resistivity; 1.5° in phase), 2-D templates and thresholds stayed fixed.

| Metric | Base → fine | Change and interpretation |
|---|---|---|
| Joint forced misses, S1–S4 | S1 13.51→20.23%; S2 58.78→66.04%; S3 89.94→93.03%; S4 99.98→99.99% | **+0.01 to +7.25 pp** across the four ranked cases, conditional on a true bridge before screening. |
| Centred M000/M013 reference | 46.81→54.85% | +8.04 pp; excluded from the four-scenario range and ranks. |
| S1, TM-only forced miss | 45.51→57.53% | **+12.02 pp**, the largest TM shift. |
| S2, joint error if issued | 58.74→79.43% | **+20.69 pp**; an extreme-tail ratio, not a miss rate or an unconditional error. |

Changes use unrounded probabilities. For joint S2 the probability of issuing a label fell from about 4.30 × 10⁻⁵⁹ to 3.12 × 10⁻⁶⁰. Withholding rounds to 100%; issuance is not mathematically zero. Retain this conditional diagnostic with the issuance probability, not as a practical accuracy estimate. **Fig. 12c** plots pooled errors and withholding per draw; **Table S18** gives the grid comparison. Two meshes at one aspect ratio do not establish grid convergence or a universal strike threshold.

## 4. What changed and what did not

- **Changed:** the two Wave 4 selected 10% objective inversions disappeared. G changed from +14.241987 to −14.745954 (L2) and +0.497033 to −0.077997 (IRLS). All 6/6 selected groups now pass G ≤ 10⁻⁶ even without slack. The lowest selected WRMS changed from 3.3379 to 3.3378.
- **Confirmed:** ΔW = disconnected minus connected WRMS. At 10%, L2 gives −0.003923 and IRLS +0.003241; the signs hold for all four starts in each penalty. Doubled-resolution fixed-model checks give −0.004090 and +0.003069. These comparisons cannot override absolute misfit.
- **Unchanged field decision:** 0/18 selected fits meet WRMS ≤ 1.089941. Gate 1 fails in every group; Gate 2 is `not_reached`. All six triplets retain `abstain_absolute_misfit`. The 3.4–4.5 km same-profile target is not an independent test of the synthetic 10–15 km target. Abstention proves neither a gap nor a bridge; electrical connectivity alone would not establish a fluid pathway.
- **Unchanged 3-D decision:** joint and TM miss ranks remain S1 < S2 < S3 < S4; TE remains S3 < S4 < S2 < S1 (unrounded). All 13 rows fail the combined criteria on both grids. The underlying rates are not invariant.

## 5. Integrated check and remaining release work

**Open: integrated source-language check.** The command below exited 1 after the baseline, stored-data and Fig. 12 checks passed. The message was `manuscript: swapped off-grid denominators`. The manuscript gives the correct rates: 50,845/65,536 withheld (77.58%), 5,185/65,536 wrong overall (7.91%), and 5,185/14,691 wrong among issued labels (35.29%). The pattern spans separate clauses in §3.6 and Fig. 12e. A second pattern in Fig. 4 treats the pair symbol as a catalogue risk even though the caption distinguishes them.

**Three wording changes for the source editor** (line numbers refer to the checked manuscript snapshot):
1. §3.6, line 132: end the withholding sentence at “(77.58 per cent).” Start the next sentence with “The other 14,691 draws received labels.”
2. Fig. 12e, line 282: after “7.91%”, begin the next metric with “; error conditional on a label 5,185/14,691 (35.29%).”
3. Fig. 4, line 110: “The joint symbol for the expanded family marks only the M143–M111 pair error (46.90 per cent).” Keep the following sentence about the 47.39% catalogue lower bound.

Together these edits passed the language check **in memory only**. No TeX or verification script was changed by the documents specialist. Recheck the actual integrated sources before release.

```text
python -B wave5_work/shards/verify_wave5.py --stored-only --highlights wave5_work/final_docs/Highlights.txt
```

- [ ] Rebuild the final PDFs from the release sources. Cross-check abstract, figures, Table 4 and Tables S14/S17/S18 against the revision log, including page numbers and pre-rounding differences. Check each mention of reported/5%/10% errors and the three screening denominators.
- [ ] Assemble the new LaTeX and Data S1 archives, including the numerical logs, commands, frozen input dependencies, raw histories, merged results, tables and plotting code. Do not submit private workflow transcripts or substitute the old ZIPs. Ensure the paper's data statement matches the actual archive.
- [ ] Generate a fresh release SHA-256 manifest, extract into a new directory, verify hashes, compile and run the integrated verifier there. Confirm upload filenames and file types. These release-level checks are distinct from the numerical replay above.

## 6. Author confirmation before Editorial Manager upload

- [ ] Hanlin Wu: confirm sole and corresponding authorship, contribution roles, institutional affiliation, contact details and permission to submit.
- [ ] Confirm acknowledgements and all contributors, the USGS citation and reuse terms, **No funding**, competing interests and the intended publication option.
- [ ] Verify actual AI/tool use against the exact disclosure in the manuscript, supplement and form. In particular, confirm that **“solely to improve the readability and language”** is accurate, including any assistance with software, calculations or analysis. If it is not, revise all declarations consistently before upload. The source wording was retained as requested; matching bytes does not establish that it is true.
- [ ] Approve the final abstract, cover letter, highlights and the limits of the field interpretation. Check originality, prior publication and exclusive submission before making any author attestations.

## 7. SHA-256 evidence snapshot

The baseline verifier's inventory digest for 133 CSV/NPZ files is `2d24601a368dc9c26cec4e353c9cfddc6b210ccf80f14894471ea3379250abf0`. All 38 pinned source hashes, 12 raw JSON/NPZ hashes and five merged CSV/NPZ hashes in the numerical provenance records were rechecked. The following SHA-256 entries are relative to the project root. This snapshot covers the principal inputs, runners, data, tables, figure, working TeX/PDF builds and the other four documents; it excludes this self-referential file and is not the final distribution manifest.

```text
4597473d63d67fab5d249d9b3a98d02b99e082b6f780c2f109201fd47822b06e  wave4_baseline_release/MT_connectivity_PEPI_final.pdf
fc6a6e34a8a5e9107098014f496d446e9442c61ca15d885257720b9c5ac9994d  wave4_baseline_release/Text_S1_final.pdf
415c1717c171eaf3bf07f1e4099a8e530bfc7df9d9b0f1d5da0096a0ca52f719  wave4_baseline_release/Submission_fields.txt
66e4cf6ebd55bb83654ed3bb21601d000418543d2e15788cc8073f2fb6ca7d35  MT-connectivity-GJI/declarations.tex
c5d26888a3b19cb6776476807fc3fef92668ac53164c4a06687b7eb2c59f1c0f  MT-connectivity-GJI/data/source/edis.zip
802f2aeb64a65c3a7e8d6824f9cbd8f36a08cc2f840839951defdc44d957d7ec  MT-connectivity-GJI/data/umatilla_profile_models.npz
04db34c174a92e9dad7a1eda453debbadc64c21de0d4710826f7ce73d05aab58  MT-connectivity-GJI/data/umatilla_profile_demo.csv
66395a53daecd3b19a10442bbf7144e45e6c74faae6ad7e229f8e7591ce7b0a8  MT-connectivity-GJI/data/umatilla_profile_summary.json
a1adf1702f12b227710e42b8a235d6e8a50c93a1a017e3e79dca96c3cf28bdc9  MT-connectivity-GJI/data/wave4_3d_blind.csv
39b8b3e8b30c24465e18d89560069f2b8d3821d8a09d170c2eec4ac1f4d7f313  MT-connectivity-GJI/data/wave4_3d_summary.json
d5b41426ff78951a56d3fc5f954d4662c3e08f4fc24c17dae2892ce0efeab823  MT-connectivity-GJI/field_profile_demo.py
e2caad735c61a8d52e528f22c4922f0df9230b255a0fcaed67a86b103e644556  MT-connectivity-GJI/wave4_3d_blind.py
bd485b8beab95dc508b98a9622aee3221faa09f5005e3b9d994723ebbf8b19ae  wave5_work/WAVE5_TASK_SPEC.txt
8b08a6fee0f2a2d68fb82d46561a38a9120320e92541901157057eb3a2fe0e64  wave5_work/shards/draft_submission_docs.json
8f9db1f1fc9494fce6d4c5258779c7c21cc36988fcb571f9c236930b6081a513  wave5_work/shards/run_uma_reported.py
6b304102e2048876fea92a73c9ac5d56b9650405f44368448555c6f0be4c7b25  wave5_work/shards/uma_reported.json
dfed07ca84200aefee591ad24db1d8b496d56668bc7d89a38dbfac92ced13881  wave5_work/shards/uma_reported.npz
f18ed6e816923a2a5fe28cc8ab8515f1285501fdf359feb1677768b888b97f17  wave5_work/shards/run_uma_5pct.py
01849a544cb0d17d65aa47b8e6974088b832e1ce1265c899305e87852613d052  wave5_work/shards/uma_5pct.json
6ae95f4d09a7604bf7c4e13b11bf9176e4101ada0f15c0e1b599bcfe3229f20f  wave5_work/shards/uma_5pct.npz
25af24bce872a4812bc9c10b147cffcf0b51fc0f08d83671ec25cd81f1d94b9c  wave5_work/shards/run_uma_10pct_L2.py
2b2f3f2a94ddbf954435f43c0a57df910a7e49601a7fd43d38c26403cc40cde7  wave5_work/shards/uma_10pct_L2.json
a77ed82462fc395446db12194d7a4f4932af14fad19f52ae5b9f3604da3fd89f  wave5_work/shards/uma_10pct_L2.npz
abbef69cc582406babb6ee40514943de0d34819c050acb014bcdc655acc80779  wave5_work/shards/run_uma_10pct_IRLS.py
d3c2b81ba6b9bd98b0b4f4358ecf22ad0dd6f23cfb2946a854e70b86e268a1a9  wave5_work/shards/uma_10pct_IRLS.json
8f12cf5744384d709cfe6e98717578bbd23329871e1c8092ec08315754f07eda  wave5_work/shards/uma_10pct_IRLS.npz
40b84208c51340bf23b5defac7498656ca9352881e11177bc7e05ba3c356747e  wave5_work/shards/run_fine3d_part1.py
44a93d2fa6097ddae673c9cf28ea8c5220ea768f9b853014316b3ab6891dcacd  wave5_work/shards/fine3d_part1.json
99cbef9b2e52ca2447f8641fd76cad137f2d79431246664bf9f0f45adc47a29a  wave5_work/shards/fine3d_part1.npz
8286172ac4a2d4c864683d8b27ab776714dd1d65adaca12ecd653e730300fd97  wave5_work/shards/run_fine3d_part2.py
965def43489845db0e625dadd0211ba3e1e6d1a6a68b823981b96b3d10477c3c  wave5_work/shards/fine3d_part2.json
5170e468a69364d1553c38b00a4e8538a650d7535c9fc8d06deab37f7f34b079  wave5_work/shards/fine3d_part2.npz
647398e445f165b6710db096d23cbd5e76e7dfbdf7782599ab1061315c63263e  wave5_work/shards/merge_wave5.py
8d25f4ecee8eeb09edfeaabd028abdfb60da7b30a2da1243cd9df451cfe2dc40  wave5_work/shards/plot_fig12_wave5.py
30c17a0fcd727c61c88cd4b03a39f661be8e7ec1730889b574eded53f4f947e7  wave5_work/shards/verify_wave5.py
fab15c4ae4678fb41257dac18fbf6f7c2205c40dc4e56d5725ecb8aa67319853  MT-connectivity-GJI/data/wave5_umatilla_profile_demo.csv
5497ec1d374cfc32b29ee4d03197be00b3b7a28570f46350b2c4334d7c6e4315  MT-connectivity-GJI/data/wave5_umatilla_multistart.csv
8296a6da32121f2a7fa5b4084d0d23929bb3de962552f1b1b1c0f0ef419e00de  MT-connectivity-GJI/data/wave5_umatilla_profile_models.npz
f25cb6c997423147e60a17905c9a1b9f32105c56fe4dd426abd173779dabd826  MT-connectivity-GJI/data/wave5_umatilla_summary.json
24e2a520b96b27a73bb807a0fb762b00fe9e8753b73c7e50ae17334896bbe448  MT-connectivity-GJI/data/wave5_3d_fine_h1.csv
ee3c29407a29b7457d93539f60f4b5ebe612b086d31def549c90f0451b570d04  MT-connectivity-GJI/data/wave5_3d_fine_h1.npz
0a2455618d44e85a10e0bf8b7880923e014ce08dccdef67ee34f3b6d6e674ff5  MT-connectivity-GJI/data/wave5_3d_fine_h1.json
180e1f8ba6c5d9de510ea967f44b7dc62f0edf2281dbd1acf25f18e895f73a5b  wave5_work/shards/generated_tables/table4_wave5.tex
8c15ef9ab890975cf0d8a0311c6885d51651ab0767a870d84cc5e5fa323d78de  wave5_work/shards/generated_tables/tableS14_wave5.tex
636d5a0da1c9ece8b73a6bd0c863994f353639bade11cd2d705b560f58cd1200  wave5_work/shards/generated_tables/tableS17_multistart.tex
12b7089ae11a1c345ca438e431571216b7da593c09c6bd1b3573fdd68b4200a2  wave5_work/shards/generated_tables/tableS18_3d_mesh_sensitivity.tex
6465a0f22d7b72e338033160159da0b26474f485e1ff0c566bbfbca20a745ed3  wave5_work/shards/generated_tables/wave5_key_numbers.json
722dec7589612b283746f1fd0f31287d7c31a835552f3955ed579edba3d5f1fa  MT-connectivity-GJI/figures/fig12.pdf
2afbfa005cfa21a80ffd2b4c2a811b09bc2553ce361964dd549522e530939923  wave5_work/fig12_preview.png
f6f123c79512c726d13bedaa9d3458c924de79514417938a294e8b94fb3cc2e7  MT-connectivity-GJI/manuscript.tex
b98dccbcd99ff1859429e6ae0f19c71e460cd80de4eb60ae43c8878da207a24f  MT-connectivity-GJI/validation.tex
5486a4b214bcf9d8d37980d11bb196721e7d54d220353ce017008ee9a1530c86  wave5_work/tmp_build_main/manuscript.pdf
62ca6d96171da18d98d878c4df447de76901447ddaa6938a1fde4c3e48a37c0f  wave5_work/tmp_build_supp/validation.pdf
7ee9eb3e9176bbbf7399df2065daaa55daa60378f5b3123b6722a1335a883848  wave5_work/final_docs/Cover_letter.txt
04ef49a232b06212cf12e462c8dc5d68a15cdcb801fbd1d467054e8e79d7892b  wave5_work/final_docs/Highlights.txt
f778767e2cc682dd25427c13cf4b5b31e0b2813a08987e4ba63d281e8fbf40c3  wave5_work/final_docs/Submission_fields.txt
ab2d7818e2a4d7ec4284d9260cda1bab25b2b6bbfdd204f61a1490583ec6ef87  wave5_work/final_docs/WAVE5_REVISION_LOG.md
```
