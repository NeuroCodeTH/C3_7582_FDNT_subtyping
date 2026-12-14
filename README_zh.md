# 新版 C3 FDC–NT 分型与 mRS 组间比较

该包在服务器读取成功运行的 7,582 人临床名册及其三份随访特征快照。默认源目录为 `/data02/linzhenzong/GB2/Pan-neuro/C3_CV/results_c3_7582/run_20261213_154153`。

```bash
conda activate r2sn
python -m zipfile -e C3_7582_FDNT_subtyping.zip C3_7582_FDNT_subtyping
cd C3_7582_FDNT_subtyping

python -Bu run_c3_fdnt_subtyping.py --check-only
python -Bu run_c3_fdnt_subtyping.py
```

通常使用之前能读取新版 C3 归档的账号。程序会核对完成记录、输入快照的 SHA-256 及 mean SDC 来源。`--check-only` 显示临床人数、特征匹配人数、实际可聚类人数、可进入各时点检验的新纳入人数。请使用该输出核对覆盖。默认仅纳入至少一张原随访特征表可匹配且九项特征完整的患者，同一患者只聚类一次。后续 mRS 检验沿用每个时点的原纳入名册及有效 0–6 分。指定其他成功运行目录可用 `--source-run`，结果目录可用 `--out-dir` 指定。

## 分型输入

- 默认以原 4S156 ABS-FDC–NT 固定九图谱的患者级 Fisher Z 为特征。从新版三张 `FDNT_absFDC_FisherZ_4S156_s156_m*.csv` 去重整合，冲突的跨时点有限值会停止运行。`--features all13` 可增加同一原始候选面板的完整 13 图谱分析。
- 可用 `--feature-csv /实际路径/患者级特征.csv` 指定经核对的全名册 Fisher Z 矩阵。该文件每人一行，包含固定九图谱或指定的全 13 图谱列，按 C3 `id` 匹配。存在多个 ID 列时，用 `--feature-id-col ID` 说明。完整 7,582 人能否都进入聚类取决于该文件的实际覆盖。
- 对最新 Analysis17 的 `within`、`volume` 或 `within_volume` 另做分型时，示例命令为 `python -Bu run_c3_fdnt_subtyping.py --analysis17-entry fixed9 --analysis17-stage pilot --analysis17-variant within`。改用已完成的正式结果时，把 `pilot` 改成 `run`。程序验证完成标记后读取对应 C3 `patient_scores.csv` 中逐图谱 Fisher Z 列。Analysis17 输出位于其他目录时加 `--analysis17-root`。

## 聚类与检验

1. 以每人一行的完整 Fisher Z 向量为输入，列内标准化后，用 K-means 比较 K=2–6。默认选取满足最小组占比 5% 且轮廓系数最高的 K，平分时优先较小 K。`--k 2` 可预先指定两组。轮廓评分在同一批患者上比较。用 20 次 80% 子抽样重估标准化及中心，在留出患者上计算与全样本解的一致性 ARI。另用全协方差 GMM 的 K=1–6 BIC 作补充诊断。K 的选择不使用 mRS。
2. 聚类编号按平均 PC1 升序确定。PC1 在分型所用的同一标准化特征矩阵上估计。三个随访分别输出各组 0–6 分布和中位数、四分位距，做 Kruskal–Wallis 整体检验及 Mann–Whitney U 两两比较。整体检验校正三个时点，两两检验统一校正计划的时点和组别组合。组间秩检验评估分布差异。
3. 每个时点在相同完整病例上做有序逻辑回归。`adjusted` 用嵌套似然比检验检验组别整体效应，调整原 9 项临床协变量、CST、mean FDC、mean SDC。`adjusted_plus_pc1` 的基础模型同时纳入连续 PC1，用于检验组别是否仍有增量关联。输出相对于第 1 组的较高 mRS OR 和 95% CI。每个回归规格内对三时点的整体 LR 检验做 Holm 校正，组别 OR 的 Wald P 另外按规格统一校正。假设为比例优势模型，程序记录收敛和设计矩阵问题，比例优势假设需在正式报告前另外检验。患者在同一时点只贡献一条记录，三个时点分别建模。

固定九图谱此前经 C3 结局筛选。本队列组别与 mRS 的分析按探索性结果解释。可用同一完整候选 13 图谱作为敏感性分析，并在独立队列检验冻结分型规则。聚类稳定性、GMM 诊断和 mRS 关联支持不同的问题，正式分型应结合这些结果以及组间特征的可复现性解释。

## 主要结果

默认保存在 `run_20261213_154153/FDNT_subtyping/run_时间戳/` 下。每次正式计算在新目录写结果，`subtyping_manifest.json` 记录源数据、覆盖、参数和各时点的模型状态。

| 文件 | 含义 |
|---|---|
| `cluster_kmeans_metrics.csv` | K、组大小、轮廓系数、抽样稳定性和选中方案 |
| `cluster_gmm_bic.csv` | K=1–6 的补充 BIC 诊断 |
| `cluster_membership.csv` | 患者 ID、类别、连续 PC1 和新纳入指示，仅保存在服务器 |
| `cluster_centers.csv`、`frozen_cluster_model.json` | 各组特征中心及用于复现分型的冻结参数 |
| `mrs_by_cluster.csv` | 各组、各时点 mRS 人数、四分位数和 0–6 频数 |
| `mrs_unadjusted_global.csv`、`mrs_unadjusted_pairwise.csv` | 未调整的整体和两两组间检验，阅读 `p_holm` |
| `mrs_ordinal_global.csv` | 调整后的组别整体 LRT。`adjusted` 是主比较，`adjusted_plus_pc1` 是连续 PC1 之外的增量检验。 |
| `mrs_ordinal_contrasts.csv` | 各组相对于第 1 组的调整后 OR、95% CI 和 Wald P |
| `mrs_pc1_effect.csv` | 12 项基础协变量调整后连续 PC1 的效应 |

运行命令示例使用现有 `r2sn` 环境。所需 Python 包为 NumPy、pandas、SciPy、statsmodels、scikit-learn、matplotlib 和 threadpoolctl。程序复用包内已锁定的上游 CV 输入读取逻辑。
