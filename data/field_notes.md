# Umatilla 误差尺度与二维 MT 连通性判别

**误差尺度来自实测，观测均值和连通标签来自合成模型。** 本试验不解释 Umatilla 的地下构造。对给定 48 个核心模型和下述无相关高斯情景，对任意允许的测站误差分配，把两个最长周期恢复到指定质量，联合最坏误判率都比恢复前两个相邻周期至少低 16.11 个百分点。这一比较固定目标站数与周期数。各周期采集工时、费用及能否达到目标精度均未知。

## 来源与异常核验

[Peacock & Pepin 2024，USGS 数据集](https://doi.org/10.5066/P9DQJTL9) 的[发布页](https://www.usgs.gov/data/magnetotelluric-and-tem-data-umatilla-indian-reservation-geothermal-resources-assessment-phase)列出 CC0 1.0 Universal，并提醒电磁尖峰干扰。2026 年 12 月 13 日复取父记录 [ScienceBase 60dcb4c5d34e3a6dca21f73d](https://www.sciencebase.gov/catalog/item/60dcb4c5d34e3a6dca21f73d) 的 [EDI 压缩包](https://www.sciencebase.gov/catalog/file/get/60dcb4c5d34e3a6dca21f73d?f=__disk__73%2Fa7%2F73%2F73a773923f988228d470ece6eb3f011b719d6846)。数据集 DOI 元数据没有单列版本编号。固定快照为 112151 字节，SHA-256 为 c5d26888a3b19cb6776476807fc3fef92668ac53164c4a06687b7eb2c59f1c0f，与原始先导试验校验值相同。[引文](field_refs.bib)中同时列出格式规范。

- 发布摘要写 2020 年 6 月、19 个 MT 测深。父记录 final_edi 目录实际含 23 个唯一 DATAID，文件头 ACQDATE 为 2020 年 7 月 9–13 日。两种口径差异未获解释。本试验以归档文件为抽样材料。um212 和 um214 的文件头坐标完全相同，故按 22 组抽取，重复坐标每次最多使用一份。
- 全部 EDI 文件声明 SEG 1.0、MTpy 1.1.5、BIRRP 5.2.1、地理坐标传递函数，ZROT 均为 345.8°，质量标记均为 0。未将标记当成可信度证据，也未推断地质走向。18 份各有 42 个频率，5 份各 41 个。文件最短周期为 0.001302–0.001844 s，最长为 1023.90–2048.00 s，部分长周期缺失。
- 共 961 个文件频率组合，两个非对角分量合计 1922 项。阻抗单位为 (mV/km)/nT，VAR 为相应平方单位。实部、虚部或方差含 EMPTY 的 64 项已剔除，未发现其他非正方差、零模或非有限值。以 10³² 表示的空值若直接相除会产生虚假的超小误差。个别非空相对误差也极大。对所有记录保留原始数值供审查。
- 对每个合成周期，先找对数周期最近者，再查有效性。要求绝对常用对数周期差不大于 0.08，约等于周期比不超过 1.202。这一容差覆盖 EDI 采样网格半个典型间距，且小于合成网格半个间距。每个 EDI 频点最多贡献一次。没有跨缺口补值。23×2×17 个候选中，46 个在 0.001 s 无匹配，2 个在 10 s 遇到空值，734 个有效。其中 97 个相对误差超过 0.20，主方案保留 637 个。
- 5.623 s 处，XY、YX 有效值各 23 个，保留 10、12 个。10 s 处各有 22 个有效值，保留 9、10 个。末期留用相对误差中位数为 0.1614 和 0.1366。门槛是分析选项，另报 0.10 和不设上限的结果。

## Methods for the manuscript

We transferred uncertainty profiles from the [Umatilla release](https://doi.org/10.5066/P9DQJTL9) to the synthetic survey. The parent archive contained 23 impedance files at 22 distinct pairs of reported coordinates. The archive count exceeds the 19 MT soundings described in the release abstract. Each assignment sampled 12 coordinate pairs without replacement in order of increasing synthetic station position. For a repeated coordinate we drew one of its two files uniformly. The two off-diagonal components of a file stayed together across all periods. We evaluated both global assignments of XY and YX to TM and TE. Neither mapping estimates the geological strike at Umatilla. We used 256 draws with NumPy seed 20261213 and the same assignments across all comparisons. Pooled quantiles summarize the 512 paired scenarios. They carry no confidence-level interpretation.

The [SEG standard, revision 1.0, sections 5.4 and 13](https://seg.org/wp-content/uploads/2025/11/seg_mt_emap_1987.pdf#page=11) describes the single VAR block as an estimate of the average of the real and imaginary component variances. We adopted a circular component-error approximation and defined \(e=\sqrt{\mathrm{VAR}}/|Z|\) after screening empty entries. The gradient of \(\ln |Z|^2\) in the complex plane is radial with norm \(2/|Z|\). The phase gradient is orthogonal with norm \(1/|Z|\) in radians. The corresponding first-order standard deviations are \(2e\) and \(180e/\pi\) degrees. Directly transferring this ratio assumes that relative precision can be transported between sites with different impedances. It does not transfer the measured impedances to the synthetic mean.

We selected the nearest reported frequency in log-period space, retained matches within 0.08 decades and excluded \(e>0.20\) before assigning the file to a synthetic station. Missing channels contribute zero information. For retained entries we specified a common Gaussian observation model across the 48 templates, with independent errors and standard deviations \(\max(0.05,2e)\) and \(\max(1.5,180e/\pi)\) degrees in the respective channels. This is a working model of relative precision. Non-Gaussian interference, full noise covariance, catalogue completeness and actual error calibration remain unverified. The approximation can deteriorate at low signal-to-noise ratios. We varied the screen, floor and scale and added a separate correlated-noise scenario.

A controlled comparison replaced all observations at either 1.778 and 3.162 s or 5.623 and 10 s with one observation per station, period, mode and channel at the original nominal precision. A replacement supplies missing entries and supersedes retained observations at those periods. Both designs leave every other channel unchanged. We label the two designs M and T. Their field effort is unknown. The comparison assumes either quality target can be reached.

## A bound for every admissible allocation

Let \(R_A(\pi)\) be the minimum over binary classifiers of the largest model-specific error on the 48 fine-grid templates for design \(A\) and a fixed allocation \(\pi\). The classifier may know the assignment. Here we use independent errors, the primary mask, the specified floors, whole profiles from distinct coordinate groups and one global component mapping. The result concerns the finite collection of synthetic means and reported profiles. The station-wise argument would require modification for correlated errors.

Fix a physical pair of opposite labels. We use M054–M099 for TM and M106–M111 for joint observations. These pairs were selected from the catalogue as witnesses. Validity of the inequalities holds for any such pair. Under design M, let \(W_{rk}\) be the squared whitened separation contributed at synthetic position \(k\) by coordinate group \(r\), taking the maximum over its files. The two components at a position always use the same file. With only one position per selected coordinate group, this maximum is attainable locally. For every allocation and any \(u_r\ge0\) and unrestricted \(v_k\) satisfying \(u_r+v_k\ge W_{rk}\),

\[
 d_M^2(\pi)\ \le\ \sum_k W_{\pi(k),k}
 \ \le\ \sum_r u_r+\sum_k v_k = B .
\]

Indeed, the sum uses each \(v_k\) once and only a subset of the nonnegative \(u_r\). Thus \(R_M(\pi)\ge\Phi(-\sqrt B/2)\), since the worst conditional risk is at least the average error for the two equally weighted witnesses. We solve one 22-by-12 maximum-weight assignment per mapping and obtain a dual bound by linear programming. We clip the group variables at zero and set \(v_k=\max_r(W_{rk}-u_r)+10^{-11}\). Every dual constraint is rechecked and the maximizing allocation is rerun through the complete mask and whitening routine. The largest primal–dual discrepancy in squared distance is below \(1.3\times10^{-10}\). These are floating-point checks on discretized responses.

For design T a single feasible classifier ignores all periods except the two restored ones. Let \(x=(Y-\mu_{\mathrm{M000}})/s_0\) on the restored channels, with \(s_0=(0.05,1.5^\circ)\). A unit vector \(w\) is constructed by convex separation and checked on all 48 projected means. Let \(a\) be the maximum disconnected projection and \(b\) the minimum connected projection. Report connected when \(w^\top x>(a+b)/2\). Its maximum conditional error is \(\Phi[-(b-a)/2]\), an upper bound on \(R_T(\pi)\) uniform over assignments. This guarantee uses the actual separation of the finite templates and does not require the optimizer to be exact.

| Observations | Largest \(\sqrt B\) over mappings | M risk lower bound | T gap \(b-a\) | T risk upper bound | Guaranteed reduction in percentage points |
|---|---:|---:|---:|---:|---:|
| TM | 0.616671 | 37.891% | 0.861468 | 33.334% | ≥ 4.55 |
| Joint | 1.476948 | 23.011% | 2.967565 | 6.894% | ≥ 16.11 |

The displayed bounds use outward rounding. If the two replacement periods in T alone incur a common standard deviation multiplier \(m>0\), the same classifier has risk \(\Phi[-(b-a)/(2m)]\). It still proves a strict improvement whenever \(m<(b-a)/\sqrt B\), giving sufficient thresholds of 1.39696 for TM and 2.00925 for joint observations across the mappings. These thresholds describe where this particular guarantee expires. They do not locate a reversal of the actual optimal design. The separate primary rows of the certificate use the original mask and scales without any restoration on the lower-bound side.

## 分配试验结果

表内为 512 个分配分别计算后，各指标的中位数，单位为百分比。区间内两个数依次是最坏模型误判率的下界和上界。原对仅比较 M000 和 M013。上下界中位数可由不同分配产生。所有反事实共用相同分配。

| 情景 | 原对 TM | 核心 TM | 核心联合 |
|---|---:|---:|---:|
| 原始 17 周期名义精度 | <0.001 | 28.31–30.56 | 4.24–5.52 |
| nominal20，主方案掩码和固定名义误差 | 0.0064 | 33.74–35.40 | 10.60–12.95 |
| primary，主方案 | 15.10 | 44.39–44.76 | 36.98–38.18 |
| half，筛选后 e 减半，保留下限 | 3.13 | 41.04–41.75 | 27.11–29.22 |
| double，筛选后 e 加倍，保留下限 | 29.25 | 46.71–46.90 | 43.01–43.73 |
| raw20，去掉误差下限 | 13.46 | 43.05–43.43 | 36.10–37.54 |
| strict10，改用 0.10 门槛 | 20.64 | 45.01–45.38 | 39.79–40.86 |
| untrimmed，所有有效匹配，仅作敏感性对照 | 14.43 | 44.28–44.65 | 36.60–37.84 |
| stress，主方案加站间相关和静移 | 20.35 | 44.94–45.15 | 39.30–40.34 |
| restore_mid，恢复 1.778 和 3.162 s | 2.41 | 39.00–40.38 | 26.32–28.40 |
| restore_tail，恢复 5.623 和 10 s | <0.001 | 30.18–32.63 | 5.75–6.61 |

主方案中原对 TM 误判率的第 5、95 百分位为 9.20%、23.09%。联合核心风险下界的相应分位为 33.32%、40.79%，上界为 34.82%、41.71%。名义精度全测网的联合最近异类对为 M103–M099，主方案 512 组中最近对变为 M106–M111 共 497 组、M109–M111 共 15 组。合成测网在这些情景下更难识别深部连接。压力方案的同周期、同通道站间相关取 0.25，在各站各极化对数视电阻率加专属且跨周期共享的静移，标准差 0.20。先按有效掩码保留子阵，再以 Cholesky 分解白化。相关参数为人为设定。

## 复算与输出

在项目根目录使用项目依赖运行。离线入口读取两个有校验的表和已有细网格正演结果。需由原始资料重新提取时，将第一行改为 python -B field.py --extract。若 tmp/field/edis.zip 存在，程序核对完整压缩包 SHA-256 后使用，否则从上述 ScienceBase 地址取得。可通过 --cache 另指定缓存目录。离线数值表遵循同一 CC0 来源。

~~~sh
python -B field.py
python -B field_certificate.py
~~~

- [field_files.csv](field_files.csv) 保留文件名、单文件哈希、原始坐标和处理版本。[field_edi.csv](field_edi.csv) 保留频率与 XY、YX 的实部、虚部和方差，包括空值标记。
- [field_quality.csv](field_quality.csv)、[field_match.csv](field_match.csv) 和 [field_period.csv](field_period.csv) 分别展示逐文件、逐目标周期匹配和汇总质量统计。
- [field_allocations.csv](field_allocations.csv) 记录 256 组整站指派。[field_bounds.csv](field_bounds.csv) 含 10 个情景、两种映射和两种观测组合的 10240 行。n_tm 和 n_te 计站点周期组合，各有两个标量。
- [field_summary.csv](field_summary.csv) 分别按映射与合并分配给出分位数。[field_contrasts.csv](field_contrasts.csv) 是逐分配成对比较，A_higher 计 A 的下界严格超过 B 上界的分配数，容差为 10⁻⁹。
- [field_certificate.csv](field_certificate.csv) 为全分配设计界。[field_dual.csv](field_dual.csv) 按组和站位列出权重、两侧对偶势、可行余量和达到最大值的匹配。求对偶和时每组、每个站位各取一次。[field_weights.csv](field_weights.csv) 给出两尾期可行分类器的投影系数，阈值列在证书表。风险均为 0 到 1 的概率。
