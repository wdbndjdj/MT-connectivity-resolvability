# 二维大地电磁连通性研究的证据与引文

定向检索更新至 2026 年 12 月 13 日。下列材料用于定位研究问题和检查论断，数值结果来自本项目的合成试验。未对比原作者的地下模型文件，也没有把实测论文中的地质解释当成已知真值。[BibTeX 题录](refs.bib)含 19 项，文末列出检索范围。

## English text for the introduction

Connectivity affects how magnetotelluric (MT) images are interpreted. In eastern South China, investigators inserted a 50 Ω m channel between two conductors and repeated the inversion. A resistive separation reappeared [1]. The converse problem arises in synthetic fault networks, where an inversion can split a continuous feature into apparently separate conductors [2]. At Broken Hill, evidence for shallow conductors persisted while their vertical connection to lower-crustal anomalies remained poorly constrained [3]. These examples motivate a question about the measurements themselves. How often would an observer confuse a connected section with a disconnected one if allowed to use the full data vector?

Two-dimensional MT inversion can quantify uncertainty through trans-dimensional Gaussian processes [4], Hamiltonian Monte Carlo [5] and sampling accelerated by a neural forward operator [6]. A separate line of work uses neural networks to approximate multimodal posteriors, including a demonstration in one-dimensional MT [7]. A connection is a joint property of the resistivity field. The posterior probability of a path can be estimated by testing the path in each posterior sample and summing its probability mass. Thresholding a map of marginal probabilities generally gives a different answer. Here we specify the path event before simulating any observations and compare probabilistic decisions with bounds that apply to any classifier on the specified catalogue.

An equal-prior Gaussian discrimination error has already been used to describe resolution in electrical resistivity tomography [8]. The minimax test for two convex Gaussian mean sets follows from their nearest points [9,10]. A catalogue of physical MT responses need not be convex. Consequently the closest physical pair and a separating projection on the two convex hulls answer different questions. Together they bound the worst-case probability of a wrong decision, with an explicit gap whenever the two arguments fail to coincide. The same calculations allow an observer to report both labels under an error constraint, an instance of set-valued classification [11].

A posterior probability also depends on the geometries that receive nonzero prior mass. Bayesian model selection can give extreme posterior odds when the compared models are misspecified [12]. Simulation-based inference faces a related problem when observations differ from those generated during training [13]. We examine these effects by controlling bridge depth, residual gap and resistivity contrast, measuring the frequency of confident errors as the noise scale changes. The comparison of exact finite-catalogue likelihoods and a trained classifier separates the consequences of omitted models from the additional approximation involved in learning a decision rule.

## 中文对照与引文核验

**地质问题。** 反演图中出现两块低阻体后，判断其间是否存在通道还需要单独检验。人工连桥后重新反演、连续断层被分成两段、浅部导体与深层异常的连接证据不足，分别展示这一问题的不同侧面。本研究把判别对象移到观测空间，追问在已知正演和误差模型时，任何决策程序至少会错多少次。

- [1] [Scientific Reports 的华南通道试验](https://pmc.ncbi.nlm.nih.gov/articles/PMC7403324/)　zhang2020。方法部分及补图 S5。以加入 50 Ω m 通道的模型重新开始反演，高阻隔带重新出现，整体失配由原来的 2.37 变为 2.41。这个差值本身没有误判率含义。[出版页的建议引文](https://www.nature.com/articles/s41598-020-69777-3#citeas)和 [Crossref](https://api.crossref.org/works/10.1038/s41598-020-69777-3) 将前两位作者登记为 Kun, Z. 与 Qingtian, L.。网页署名是 Kun Zhang 与 Qingtian Lü。题录保留官方建议引文的姓氏字段，内部键沿用 zhang2020。
- [2] [Kirkby & Doublier 2024](https://doi.org/10.1080/08123985.2022.2144212)　kirkby2024。三维合成断层网的测网和网格试验。讨论部分明确提醒表观断开可能来自反演。卷期年为 2024，DOI 字符串中的 2022 并非卷期年。
- [3] [AlQahtani 等 2026](https://doi.org/10.1029/2026JB035666)　alqahtani2026。正文第 4 页讨论连接敏感性，指向补图 S27–S29。C1、C2、C3 对应浅部异常。浅深连接证据不足无法排除历史成因关联。

**反演目标。** 跨维抽样、哈密顿蒙特卡洛及神经网络辅助正演都能构建电阻率后验。对每个样本分别检查路径，再累加样本权重，才能直接回答给定阈值下的连通概率。单独看每个网格的边缘分布会丢失路径所需的联合信息。例如一条通道只含两格且每格为低阻的概率均为一半，在两格状态完全同步和完全互斥的情况下，通道连通概率分别为一半和零。

- [4] [Blatter 等 2021](https://doi.org/10.1093/gji/ggab110)　blatter2021。二维 MT 跨维高斯过程、模型样本及不确定度。
- [5] [Peng 等 2024](https://doi.org/10.1093/gji/ggae131)　peng2024。二维 MT 哈密顿蒙特卡洛和后验不确定度。
- [6] [Liao 等 2026](https://doi.org/10.1093/gji/ggag134)　liao2026。扩展 Fourier DeepONet 代理正演结合可逆跳跃马尔可夫链蒙特卡洛。该文以神经网络加速抽样中的正演计算。本文的小型神经网络直接估计连接标签概率，任务不同。
- [7] [Rodriguez 等 2023](https://doi.org/10.1093/gji/ggad362)　rodriguez2023。多模态变分自编码器表征后验，示例为一维 MT。不能据此声称二维路径概率已完成校准。

**决策边界。** 高斯二点误差、凸集最近点检验和集合值分类都有明确前例。有限目录中，一对真实物理响应的最小距离给出所有规则的最坏误判率下界。一个实际可用的分离方向给出上界。最近凸包点可以是多个响应的加权平均，通常没有对应的地下模型。以该均值为中心的高斯分布与对多个高斯分布按同权重混合也不同。两界不重合时，宜同时报告间隙。

- [8] [Choi 2026](https://academic.oup.com/gji/article/247/2/ggag370/8789686)　choi2026。附录 E 将简单假设下的等先验高斯最优误判率用于电阻率层析成像。公式与其电法应用均已有前例。
- [9] [Goldenshluger 等 2015](https://doi.org/10.1214/15-EJS1054)　goldenshluger2015。复合假设的凸优化框架。参见[作者公开稿](https://arxiv.org/abs/1311.6765)的高斯观测情形。
- [10] [Guigues 等 2020](https://doi.org/10.1214/19-AIHP1022)　guigues2020。[公开稿](https://arxiv.org/pdf/1705.07196)第 1–2 页公式 (1)–(2) 附近直接给出单位协方差下两个不相交凸集的最近点检验和精确极小极大风险。应用于离散目录前须说明凸化的影响。
- [11] [Sadinle 等 2019](https://doi.org/10.1080/01621459.2017.1395341)　sadinle2019。给定错误约束，最小化返回标签集合的平均大小。本文的逐模型错误上限及最坏拒判概率是更具体的准则。

**模型错设。** 候选库若排除了真实几何，噪声降低后错误类别可能得到更高后验概率。解析后验和训练所得的分类器应分开评价。给出高置信误判的联合概率时，需要同时写明对应的真值范围、置信门槛和噪声尺度。只含断开模型的留出组可以估计假阳性率，无法单凭该组估计有实际部署意义的双类校准。

- [12] [Yang & Zhu 2018](https://doi.org/10.1073/pnas.1712673115)　yang2018。大样本、模型错设与后验极化。该文研究系统发育模型。本文固定数据维数、改变噪声标准差，高置信误判的具体概率应由本文公式给出。
- [13] [Schmitt 等 2024](https://doi.org/10.1007/978-3-031-54605-1_35)　schmitt2024。神经网络摊销贝叶斯推断中的模型错设诊断，[公开稿](https://arxiv.org/abs/2112.08866)。会议召开于 2023 年，正式论文集为 2024 年。

## 方法和讨论中可用的补充引文

| 主题与文献 | 引用键 | 可支持的说法 |
|---|---|---|
| [二维极化与界面条件，Schaa 等 2016](https://doi.org/10.1088/1742-2132/13/2/S59) | schaa2016 | 沿走向电场和磁场对应两种独立极化。参考其垂直接触试验，注意坐标命名可互换。 |
| [静移，Jones 1988](https://doi.org/10.1190/1.1442533) | jones1988 | 理想静移在对数视电阻率中表现为站内跨周期共用的偏置，保持相位。本站间相关系数和静移方差均为人为压力测试参数。 |
| [三维效应，Siripunvaraporn 等 2005](https://doi.org/10.1111/j.1365-246X.2005.02527.x) | siripunvaraporn2005 | 用二维模型拟合三维响应可能引入伪像，当前无限走向几何不能外推至有限走向。 |
| [最小范数点，Wolfe 1976](https://doi.org/10.1007/BF01580381) | wolfe1976 | 可对两凸包之差求最小范数。数值精度应由可行点距离和实测投影间隔共同检查。 |
| [概率评分，Gneiting & Raftery 2007](https://doi.org/10.1198/016214506000001437) | gneiting2007 | 二元 Brier 损失和对数损失为严格适当评分。可靠性、分辨力等因素均会影响总体评分。 |
| [神经网络校准，Guo 等 2017](https://proceedings.mlr.press/v70/guo17a.html) | guo2017 | 可按预测概率分箱核对实际频率。分箱选择及平均权重应保留，避免用单个平均误差概括所有子组。 |

## 贡献边界

可主张的贡献是同一组二维模型中同时量化极化、可容许的桥与余缝几何、误差条件和概率决策的关系。设计中的等宽补偿、无补偿及弱导缝应分别陈述。添加电阻率 12 或 30 Ω m 的缝会改变导电性质，在小于 10 Ω m 的路径定义下仍记为断开。电性连通、流体通道和渗透率不能直接等同。

检索以英文期刊页、论文公开文本及 Crossref 题录交叉核对为主。关键词围绕 magnetotelluric conductor connectivity、fault splitting、channel sensitivity tests、TE TM、Bayesian inversion、neural posterior、Gaussian hypothesis testing、Euclidean separation、misspecification 和 set-valued classification 组合。已覆盖直接反例及方法前例，尚未进行系统综述或数据库全量查新。论文中不宜宣称首次发现极化差异、首次人工连桥、首次提出二点误判界或首次揭示模型错设过度自信。
