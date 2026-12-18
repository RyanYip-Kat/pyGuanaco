# pyGuanaco API Usage

本文按分析任务介绍 `pyGuanaco` 的主要 API、关键参数、返回值和 AnnData 字段。
示例使用仓库的真实测试数据和当前 `output/` 产物；文档中使用的稳定图片快照位于
[`docs/assets/`](docs/assets/README.md)。

> 项目入口、安装和完整流水线说明见 [`README.md`](README.md)，数据结构与视觉设计
> 约束见 [`design.md`](design.md)。

## 0. 环境与常用导入

```bash
uv pip install --python .venv/bin/python -e ".[dev]"
uv pip install --python .venv/bin/python -e ".[atac,export]"
```

```python
import anndata as ad

from pyguanaco import (
    CellSelection,
    SingleCellView,
    get_marker_features,
    get_marker_genes,
    plot_dot,
    plot_embedding,
    plot_embedding_comparison,
    plot_embedding_features,
    plot_groups,
    plot_matrix,
    plot_violin,
    run_test,
)
```

## 1. 工作流与模块索引

| 任务 | 主要 API | 关键结果 |
|---|---|---|
| 读取 10x ATAC | `read_10x_atac`、`process_10x_atac`、`validate_atac_adata` | AnnData / H5AD |
| ArchR 对齐 ATAC QC | `add_atac_qc_metrics`、`flag_atac_qc`、`filter_atac_qc`、`summarize_atac_qc` | `obs`、`uns["ATAC_QC"]`、QC 表 |
| Peak2GO 通路富集 | `GeneSetCollection`、`gene_sets_from_mapping`、`load_msigmetabolismdb`、`run_peak2go_enrichment`、`get_peak2go_results`、两个 Peak2GO 绘图 API | `uns["Peak2GO"]`、`obsm`、富集表和图 |
| 统一数据视图 | `SingleCellView`、`CellSelection` | 子集表达/可及性、嵌入坐标 |
| RNA/ATAC 可视化 | `plot_dot`、`plot_matrix`、`plot_embedding`、`plot_violin`、`plot_groups` | Plotly `Figure` |
| 多基因嵌入与插补对比 | `plot_embedding_features`、`plot_embedding_comparison` | 每个 marker 的 raw/imputed、GeneScore/GIM 图 |
| marker 热图 | `marker_heatmap`、`plot_marker_heatmap` | Plotly heatmap |
| 差异分析 | `get_marker_features`、`get_marker_genes` | marker 表、assay 数组 |
| GeneScore / 插补 | `add_gene_score_matrix`、`add_impute_weights`、`impute_gene_scores` | `obsm` / `obsp` |
| scATAC–scRNA 整合 | `add_gene_integration_matrix`、`get_gene_integration_matrix` | `obsm["GeneIntegrationMatrix"]`、预测 `obs` |
| Motif 扫描与 deviation | `add_motif_annotations`、`add_bgd_peaks`、`add_deviations_matrix` | `varm`、`obsm["MotifMatrix_z"]` |
| Motif 富集与 footprint | `motif_group_enrichment`、`add_footprints`、`plotFootprints` | 表格、Plotly 图 |
| Peak→gene / co-accessibility | `annotate_peak_table`、`add_peak2gene_links`、`add_co_accessibility` | `uns` 关联表 |
| Positive TF-Regulator | `identify_positive_tf_regulators`、`plot_tf_regulators` | TF 判定表、散点/火山图 |
| 降维、聚类、轨迹 | `add_iterative_lsi`、`add_umap`、`add_clusters`、`add_trajectory` | `obsm` / `obs` / `uns` |
| 拼图与导出 | `stack`、`build_report`、`write_report`、`save` | Plotly / HTML / PNG / JSON |

## 2. AnnData 数据契约

`pyGuanaco` 的计算函数直接接收 `AnnData`，不依赖 ArchPy 或 Arrow。

| 字段 | 用途 | 典型名称 |
|---|---|---|
| `X` | RNA 表达矩阵或 ATAC peak counts | cells × features |
| `layers` | 保留的计数/峰矩阵 | `PeakMatrix` |
| `obs` | 样本、cluster、QC、pseudotime | `Clusters`、`n_fragments` |
| `var` | peak 坐标或基因元数据 | `chrom`、`start`、`end` |
| `obsm` | 降维、GeneScore、motif deviation | `X_lsi`、`X_umap`、`GeneScoreMatrix`、`MotifMatrix_z` |
| `obsm`（整合） | scRNA 锚点转移得到的伪表达 | `GeneIntegrationMatrix` |
| `obsp` | 细胞图或 MAGIC 转移矩阵 | `MAGIC_weights` |
| `varm` | peak × motif 匹配矩阵 | `Motif_matches` |
| `uns` | 注释、参数和可序列化结果 | `gene_annotation`、`PositiveTFRegulators` |

## 3. 数据读取、转换与视图

### 3.1 10x ATAC 读取与转换

```python
from pyguanaco.io import (
    process_10x_atac,
    read_10x_atac,
    validate_atac_adata,
)

adata = read_10x_atac(
    "/home/ye/Data/UVR-17-Q-ATAC/outs",
    matrix_kind="filtered",
    gtf_path="../ArchPy/genome/gencode.v38.annotation.gtf",
    genome_fasta="../ArchPy/genome/GRCh38.p13.genome.fa",
)
validate_atac_adata(adata)

process_10x_atac(
    "/home/ye/Data/UVR-17-Q-ATAC/outs",
    "testdata/atac/UVR-17-Q-ATAC.h5ad",
    matrix_kind="filtered",
    min_peaks=0,
    min_fragments=0,
)
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `matrix_kind` | `"filtered"` | 使用 Cell Ranger 过滤矩阵或 raw matrix |
| `sample` | `None` | 覆盖样本名 |
| `gtf_path` | `None` | 附加基因注释和最近基因 |
| `genome_fasta` | `None` | 保存 FASTA 路径并附加参考信息 |
| `min_peaks` / `min_fragments` | `0` | 细胞 QC 阈值 |

转换后的 `obs` 包含 Cell Ranger QC、深度和聚类列；`obsm` 包含 `X_lsi`、
`X_tsne` 和可选的 `X_cellranger_motifs`。

### 3.1.1 ArchR 对齐的 ATAC QC

`pyguanaco.qc` 针对 `process_10x_atac`/`read_10x_atac` 生成的 AnnData 计算
逐细胞 QC，且不依赖 ArchPy 或 R。

```python
from pyguanaco import (
    add_atac_qc_metrics,
    filter_atac_qc,
    flag_atac_qc,
    get_atac_qc_metrics,
    plot_atac_qc_distributions,
    plot_atac_qc_scatter,
    plot_atac_qc_summary,
    summarize_atac_qc,
)

add_atac_qc_metrics(
    adata,
    blacklist=None,       # 可选 BED；不传时使用 Cell Ranger blacklist 比例回退
    nuc_length=147,
    tss_window=101,
    tss_flank=2000,
    tss_norm=100,
    promoter_upstream=2000,
    promoter_downstream=100,
    threads=4,
)

qc_table = get_atac_qc_metrics(adata)
flag_atac_qc(
    adata,
    min_tss=4.0,
    min_frags=1000,
    max_frags=100000,
)
summary = summarize_atac_qc(adata, group_by="sample")

qc_scatter = plot_atac_qc_scatter(adata, log_x=True)
qc_distributions = plot_atac_qc_distributions(adata)
qc_pass_summary = plot_atac_qc_summary(adata, group_by="sample")

# 返回只含通过细胞的 AnnData copy；原 adata 保留全部细胞与 PassQC
filtered = filter_atac_qc(
    adata,
    min_tss=4.0,
    min_frags=1000,
    max_frags=100000,
    min_peaks=None,
    max_nucleosome_ratio=None,
    max_blacklist_ratio=None,
)
```

| 指标 | 定义 | 说明 |
|---|---|---|
| `nFrags` | fragment 行数 | 与 ArchR 一致，不乘以第 5 列 `count` |
| `ReadsInTSS` / `TSSEnrichment` | TSS 中心 101 bp 与两侧 `±1900–2000 bp` 背景的 endpoint 计数和归一化比值 | `minNorm=0.2`，TSS 去重 |
| `nMonoFrags` / `nDiFrags` / `nMultiFrags` | `<147`、`147–293`、`>=294 bp` fragment 数 | 可配置 `nuc_length` |
| `NucleosomeRatio` | `(nDiFrags + nMultiFrags) / nMonoFrags` | 无 mono fragment 时为 NaN |
| `ReadsInPromoter` / `PromoterRatio` | promoter endpoint 数；比例除以 `2 × nFrags` | 默认上游 2000 bp、下游 100 bp，并考虑链方向 |
| `ReadsInBlacklist` / `BlacklistRatio` | blacklist endpoint 数；比例除以 `2 × nFrags` | 未提供 BED 时仅回退计算比例 |
| `nPeaks` / `nCounts` | 非零 peak 数和矩阵总 counts | 来自 `obs` 或直接从 `X` 计算 |

`flag_atac_qc()` 写入 `PassQC` 和 `QCReason`；`filter_atac_qc()` 返回过滤后的
AnnData copy。参数、指标来源、阈值和失败原因计数保存到
`adata.uns["ATAC_QC"]`。

`process_10x_atac.py --run-qc` 的常用参数：

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--run-qc` | `False` | 显式启用 QC；不传时保持原转换行为 |
| `--qc-dir` | `<output stem>_qc` | QC 表和图输出目录 |
| `--qc-figure-format` | `png` | `png/svg/pdf/html` |
| `--qc-min-tss` | `4.0` | 最低 TSS enrichment |
| `--qc-min-frags` / `--qc-max-frags` | `1000` / `100000` | fragment 数上下限 |
| `--qc-min-peaks` | `None` | 可选最低 peak 数 |
| `--qc-max-nucleosome-ratio` | `None` | 可选 nucleosome ratio 上限 |
| `--qc-max-blacklist-ratio` | `None` | 可选 blacklist ratio 上限 |
| `--qc-threads` | `4` | 存在 `.tbi` 时 POSIX 并行工作进程数 |
| `--qc-no-filter` | `False` | 保留全部细胞，仅写 `PassQC` 标注 |

输出包括 `atac_qc_metrics.csv`、`atac_qc_summary.csv` 及
`figures/atac_qc_scatter.*`、`figures/atac_qc_distributions.*`、
`figures/atac_qc_pass_summary.*`。

### 3.2 SingleCellView 与 CellSelection

`SingleCellView` 统一 RNA、ATAC 和 backed AnnData 的绘图读取接口。它只按请求
读取目标特征，不会在初始化时物化完整矩阵。

```python
from pyguanaco import CellSelection, SingleCellView

view = SingleCellView(adata, embedding_key="X_umap")

selection = CellSelection(
    ["cell_001", "cell_002"],
    label="Candidate cells",
)

fig = plot_embedding(
    view,
    "Clusters",
    selection=selection,
    cmap="stallion",
)
```

| API | 用途 |
|---|---|
| `SingleCellView(adata, modality=None, embedding_key="X_umap")` | 包装 RNA/ATAC AnnData 或 MuData 风格对象 |
| `view.expression(genes)` | 仅读取指定基因/特征 |
| `view.has_genome_track()` | 判断 ATAC 峰或基因组轨道数据是否可用 |
| `CellSelection(cells, label=...)` | 在嵌入图和统计图中高亮细胞集合 |

## 4. 绘图 API

所有正式绘图函数返回 `plotly.graph_objects.Figure`，并统一应用
`apply_plotly_theme()`。

### 4.1 `plot_dot`

```python
fig = plot_dot(
    view,
    ["CD3D", "IL7R", "NKG7", "MS4A1", "CD14", "LYZ"],
    "agg",
    scale_by="gene",
    dot_scale="sqrt",
    color_clip=2.5,
    show_values=True,
)
```

| 参数 | 默认值 | 含义 |
|---|---|---|
| `genes` | 必填 | 待展示特征 |
| `groupby` | 必填 | 细胞分组列 |
| `scale_by` | `"gene"` | 按基因、按组或不标准化 |
| `dot_scale` | `"sqrt"` | 点面积映射；推荐 `sqrt` |
| `color_clip` | `2.5` | z-score 颜色截断范围 |
| `show_values` | `False` | 在点内显示数值 |

![RNA marker 表达与检测比例点图](docs/assets/rna-dotplot.png)

*真实数据输出：`pipeline_rna.py` 的 marker dot plot。完整结果见
[`output/rna/figures/dotplot_markers.png`](output/rna/figures/dotplot_markers.png)。*

### 4.2 `plot_matrix`

```python
fig = plot_matrix(
    view,
    ["CD3D", "IL7R", "NKG7", "MS4A1"],
    "agg",
    scale_by="gene",
    cmap="pyguanaco_zscore",
    color_clip=2.5,
)
```

`plot_matrix()` 与 `plot_dot()` 共享 `scale_by`、`color_clip` 和分组排序逻辑，
但只使用颜色编码热图。

### 4.3 `plot_embedding`

```python
group_fig = plot_embedding(
    view,
    "Clusters",
    cmap="stallion",
    point_size=3.0,
)

gene_fig = plot_embedding(
    view,
    "CD3D",
    cmap="solarExtra",
    selection=selection,
)
```

`color` 可以是 `obs` 分类列、基因名、数值向量或 `pd.Series`。分类变量自动使用
离散 stallion 色板，连续变量使用 `solarExtra` 或指定的连续色图。

#### 多 marker 与 ImputeWeights 对比

`plot_embedding_features()` 同时读取多个 marker，但只会对请求列执行
`W**td` 扩散，不会创建完整的插补矩阵。`plot_embedding_comparison()` 可并排
比较 `GeneScoreMatrix`、`GeneIntegrationMatrix` 及其 raw/imputed 状态：

```python
from pyguanaco import plot_embedding_comparison, plot_embedding_features

feature_figures = plot_embedding_features(
    atac_adata,
    features=["CD3D", "MS4A1", "CD14", "NKG7"],
    matrix="GeneScoreMatrix",
    embedding="X_umap",
    impute_weights="MAGIC",
    quant_cut=(0.01, 0.99),
    cmap="horizonExtra",
)

comparison = plot_embedding_comparison(
    atac_adata,
    features=["CD3D", "MS4A1"],
    matrices=("GeneScoreMatrix", "GeneIntegrationMatrix"),
    embedding="X_umap",
    impute_weights="MAGIC",
    compare_imputed=True,
    ncols=2,
)
```

| 参数 | 默认值/可选项 | 说明 |
|---|---|---|
| `features` | 单个名称或列表 | 单 marker 返回 `Figure`，多 marker 返回 `{marker: Figure}` |
| `matrix` / `matrices` | `GeneScoreMatrix` 等 `obsm`/layer/X 名称 | 来源矩阵 |
| `impute_weights` | `None`、`"MAGIC"`、布尔值或稀疏权重 | 只对选中的 marker 列应用扩散 |
| `quant_cut` | `(0.01, 0.99)` 或 `None` | 先做分位数截断，再按矩阵默认值做 log2 |
| `log2_norm` | `None` / bool | `None` 时 GeneScore 默认 log2，GIM 默认原始尺度 |

处理顺序固定为：读取 raw 值（必要时子集插补）→ 分位数截断 → 可选 log2。
不会修改 `adata.X`、`obsm["GeneScoreMatrix"]`，也不会新增完整插补矩阵。

### 4.4 `plot_violin` 与内联统计

```python
fig = plot_violin(
    view,
    "CD3D",
    "agg",
    stats_mode="mode1",
    correction="holm",
    cmap="stallion",
    group_order=["B", "CD4_T", "CD14_Mono", "NK"],
)
```

| 参数 | 说明 |
|---|---|
| `stats_mode` | `"none"`、`"mode1"`、`"mode2"`、`"mode3"`、`"mode4"` |
| `facet_by` | 分面列，配合 `mode2` |
| `sample_key` | 样本 ID，用于伪批量 |
| `pseudo_bulk` | 先在样本层面聚合再检验 |
| `correction` | 多重比较方法，如 `"holm"` |

![CD3D 分组小提琴图与内联统计](docs/assets/rna-violin.png)

*小提琴图中的括号标注由 `plot_violin()` 与 `pyguanaco.stats` 自动生成。完整值
见 [`output/rna/cd3d_pairwise_statistics.csv`](output/rna/cd3d_pairwise_statistics.csv)。*

### 4.5 `plot_groups`

`plot_groups()` 既支持表达矩阵，也支持 `obs` 元数据、`MotifMatrix` 和任意
`obsm` 特征：

```python
fig = plot_groups(
    adata,
    feature="z:CEBPA_1",
    groupby="Clusters",
    color_by="MotifMatrix",
    plot_as="violin",
)
```

`plot_as` 可取 `"box"`、`"violin"` 或 `"jitter"`。

### 4.6 差异 heatmap

```python
from pyguanaco import marker_heatmap, plot_marker_heatmap

# 直接读取 peak DE result
fig = marker_heatmap(
    peak_de_result,
    cut_off="FDR <= 0.05 & Log2FC >= 0.5",
    n_top=10,
    scale_rows=True,
    pal="solarExtra",
)

# 直接查看 AnnData 中任意特征
fig = plot_marker_heatmap(
    adata,
    features=peak_features,
    groupby="Clusters",
    feature_labels={"chr9:107487151-107490633": "chr9:107487151-107490633 (KLF4)"},
)
```

`feature_labels` 只影响显示，不改变底层矩阵查询。`pipeline_atac.py`
（以及 `plots_de_scatac.py` 兼容入口）会自动为 peak 热图构造 `peak (gene)`
标签。设置 `n_top=10` 时，每个 group 内按 FDR
升序、Log2FC 降序选择前 10 个 marker；若严格阈值通过的 marker 不足 10 个，
则从同组剩余 feature 中按相同排序补齐。结果按 group 顺序拼接并去重；8 个
group 最多显示 80 个 feature。热图列保持 group 原顺序，不再对行做全局重排。

![带基因名的 peak 差异 marker 热图](docs/assets/atac-peak-heatmap.png)

*真实数据输出：行标签为 `peak (gene)`；数值来源为
[`output/atac/de_plots/peak_de_markers.csv`](output/atac/de_plots/peak_de_markers.csv)。*

## 5. 内联统计 API

### 5.1 `run_test`

```python
from pyguanaco import export_stats, pairwise_tests, run_test

result = run_test(
    adata.obs["CD3D"].to_numpy(),
    adata.obs["agg"].to_numpy(),
    mode="mode1",
)

pairwise = pairwise_tests(
    adata.obs["CD3D"].to_numpy(),
    adata.obs["agg"].to_numpy(),
    correction="holm",
)

export_stats([result, *pairwise], "output/rna/cd3d_statistics.json")
```

| `mode` | 统计方法 |
|---|---|
| `mode1` | 两组 Mann–Whitney U；多组 Kruskal–Wallis |
| `mode2` | 每个 facet 内运行 `mode1` |
| `mode3` | OLS：`formula="expression ~ C(group) + batch"` |
| `mode4` | 线性混合效应模型 |

`StatResult` 保存 `test`、`statistic`、`pvalue`、`pvalue_corrected`、
`effect_size`、`n_obs`、`comparison` 和 `facets`，可直接调用
`result.to_dict()`。

## 6. 差异分析 API

### 6.1 `get_marker_features`

```python
from pyguanaco.de import get_marker_features, get_marker_genes

peak_de = get_marker_features(
    atac_adata,
    group_by="Clusters",
    use_matrix="PeakMatrix",
    test_method="wilcoxon",
    max_cells=200,
    norm_by=None,
    bias=None,
    verbose=False,
)
```

| 参数 | 说明 |
|---|---|
| `group_by` | 分组列 |
| `use_matrix` | `X`、`PeakMatrix`、`GeneScoreMatrix`、`GeneScoreMatrix_imputed`、`MotifMatrix` 或 layer 名 |
| `test_method` | `"wilcoxon"`、`"ttest"`、`"binomial"` |
| `bias` | 背景匹配协变量；`None` 时自动使用可用 QC 列 |
| `norm_by` | `None` 自动处理计数矩阵；也可指定分组总计数 |
| `max_cells` | 每组最大抽样细胞数 |

返回结构：

```python
{
    "features": DataFrame,
    "groups": list[str],
    "assays": {
        "Log2FC": ndarray,
        "Mean": ndarray,
        "MeanBGD": ndarray,
        "MeanDiff": ndarray,
        "Pval": ndarray,
        "FDR": ndarray,
        "AUC": ndarray,
    },
    "match_info": dict,
    "params": dict,
}
```

### 6.2 `get_marker_genes`

```python
markers = get_marker_genes(
    peak_de,
    group_name="1",
    fdr_threshold=0.05,
    log2fc_threshold=0.5,
    top_n=20,
    direction="up",
)
```

对于 peak 结果，可以使用 `annotate_peak_table()` 增加 `gene` 列：

```python
from pyguanaco.footprinting import annotate_peak_table

markers = annotate_peak_table(
    atac_adata,
    markers,
    peak_column="name",
    max_dist=100_000,
    max_genes=3,
)
```

### 6.3 GeneScoreMatrix 与 MotifMatrix 差异分析

三个矩阵使用同一套 `get_marker_features()` / `get_marker_genes()` 返回结构，
但建议使用各自适合的阈值：

```python
genescore_de = get_marker_features(
    atac_adata,
    group_by="Clusters",
    use_matrix="GeneScoreMatrix",
    bias=[],
    norm_by="none",
    test_method="wilcoxon",
)
genescore_markers = get_marker_genes(
    genescore_de,
    "1",
    fdr_threshold=0.1,
    log2fc_threshold=0.5,
    top_n=10,
)

motif_de = get_marker_features(
    atac_adata,
    group_by="Clusters",
    use_matrix="MotifMatrix",
    bias=[],
    norm_by="none",
    test_method="wilcoxon",
)
motif_markers = get_marker_genes(
    motif_de,
    "1",
    fdr_threshold=0.2,
    log2fc_threshold=0.25,
    top_n=10,
)
```

`marker_heatmap()` 使用 `n_top` 以与 peak 相同的逻辑生成组别分块 heatmap：

```python
fig = marker_heatmap(
    genescore_de,
    cut_off="FDR <= 0.1 & Log2FC >= 0.5",
    n_top=10,
)
```

`pipeline_atac.py` 默认使用 `--motif-panel all`：`add_motif_annotations()`
接收 `motif_names=None`，扫描所选数据库全部 motif（human CIS-BP、`width=7`
下为 1,759 个 PWM、867 个 TF）。`--motif-panel curated` 才使用 8-TF PBMC
panel，显式 `--motifs` 会覆盖 panel 设置。`--top-n-motifs` 仅控制摘要图，
不会截断 `MotifMatrix`、motif DE 或 Positive TF 计算。

统一 `pipeline_atac.py` 输出下列 DE 结果，`plots_de_scatac.py` 保留兼容入口：

| 矩阵 | DE 表格 | DE marker 热图 | 直接矩阵热图 |
|---|---|---|---|
| PeakMatrix | `peak_de_markers.csv` | `peak_marker_heatmap.png` | `peak_marker_matrix_heatmap.png` |
| GeneScoreMatrix | `genescore_de_markers.csv` | `genescore_marker_heatmap.png` | `genescore_marker_matrix_heatmap.png` |
| MotifMatrix | `motif_de_markers.csv` | `motif_marker_heatmap.png` | `motif_marker_matrix_heatmap.png` |

## 7. Matrices API

### 7.1 GeneScoreMatrix

```python
from pyguanaco import add_gene_score_matrix, get_gene_scores

add_gene_score_matrix(
    atac_adata,
    use_matrix="PeakMatrix",
    max_dist=100_000,
    distance_decay=5_000.0,
    fragments_path=atac_adata.uns.get("fragments_path"),
    tile_size=500,
    ceiling=4,
    gene_upstream=5_000,
    gene_types=("protein_coding", "lncRNA"),
    exclude_chr=("chrY", "chrM"),
    scale_to=10_000.0,
)

genes = get_gene_scores(
    atac_adata,
    ["CEBPA", "GATA1", "SPI1"],
    matrix_name="GeneScoreMatrix",
    log_norm=True,
)
```

结果字段：

| 字段 | 内容 |
|---|---|
| `obsm["GeneScoreMatrix"]` | 稀疏 cells × genes 矩阵 |
| `uns["GeneScoreMatrix_names"]` | 基因名 |
| `uns["GeneScoreMatrix_gene_ids"]` | Ensembl/源注释 ID |
| `uns["GeneScoreMatrix_params"]` | 算法、gene universe、tile、gene model 与归一化参数 |

有 `fragments_path` 时使用 ArchR GeneScore 模型：fragment 两端
（`start` 与 `end`）按 500 bp tile 汇总、每个 cell-tile 限制到 `ceiling=4`，
gene body 向 upstream 扩展 5 kb，距离权重为：

```text
weight = exp(-abs(distance) / 5000) + exp(-1)
```

再乘以 inverse-gene-width scale factor，最后按细胞归一化到 `scale_to=10,000`。
`gene_types` 默认只保留 `protein_coding` 和 `lncRNA`，`exclude_chr` 默认排除
`chrY/chrM`，并按 gene symbol 确定性去重。以 GENCODE v38 为例，60,649 条原始
gene 记录会变为 36,658 个唯一基因。没有 fragments 时才回退到 PeakMatrix/TSS
兼容路径。

### 7.2 MAGIC 插补

```python
from pyguanaco import add_impute_weights, impute_gene_scores

add_impute_weights(
    atac_adata,
    reduced_dims="X_lsi",
    td=3,
    k=15,
    ka=4,
)

imputed = impute_gene_scores(
    atac_adata,
    matrix_name="GeneScoreMatrix",
    weights_name="MAGIC",
)
```

结果写入 `obsp["MAGIC_weights"]` 和 `obsm["GeneScoreMatrix_imputed"]`，不会覆盖
`adata.X` 或原始 `GeneScoreMatrix`。

### 7.3 TileMatrix 与读取辅助函数

```python
from pyguanaco import (
    add_tile_matrix,
    color_by_gene_score,
    get_gene_indices,
    get_gene_names,
)

add_tile_matrix(
    atac_adata,
    chrom_lengths={"chr1": 248_956_422},
    fragments_path="fragments.tsv.gz",
    tile_size=500,
)

names = get_gene_names(atac_adata)
indices = get_gene_indices(atac_adata, ["CEBPA", "GATA1"])
values = color_by_gene_score(atac_adata, "CEBPA", imputed=True)
```

`add_tile_matrix()` 直接读取 10x fragments，两个片段端点按 tile 计数并写入
`obsm["TileMatrix"]`；不需要 Arrow 文件。

### 7.4 scATAC–scRNA 整合与 GeneIntegrationMatrix

```python
from pyguanaco import (
    add_gene_integration_matrix,
    get_gene_integration_matrix,
)

add_gene_integration_matrix(
    atac_adata,
    rna_adata,
    use_matrix="GeneScoreMatrix",
    matrix_name="GeneIntegrationMatrix",
    reduced_dims="X_lsi",
    group_rna="agg",
    group_atac="Clusters",
    group_list={
        "TNK": {"ATAC": ["CD4_T", "NK"], "RNA": ["CD4_T", "NK", "CD8_T"]},
        "BMyeloid": {"ATAC": ["B", "CD14_Mono"], "RNA": ["B", "CD14_Mono", "CD16_Mono"]},
    },
    n_genes=2_000,
    use_imputation=True,
    scale_to=10_000,
)

markers = get_gene_integration_matrix(
    atac_adata,
    ["CD3D", "MS4A1", "CD14"],
)
```

算法采用纯 Python 实现，流程与 ArchR `addGeneIntegrationMatrix()` 对齐：

1. RNA 优先读取 `layers["counts"]`，全基因 CP10k 归一化后做 `log1p`；如果
   只有含负值的 scaled `X`，会明确报错，避免把标准化矩阵当计数。
2. `n_genes=2000` 只用于选择 CCA 的 variable features，不会限制最终输出矩阵
   列数；最终输出 gene universe 是过滤后的 GeneScoreMatrix 与 RNA `var_names`
   的完整交集，也可以用 `genes_use` 显式指定 CCA 特征。
3. ATAC 特征列按可选 MAGIC 权重执行 `W**td`；没有现成权重时由
   `reduced_dims` 自动构建，且不物化完整 `GeneScoreMatrix_imputed`。
4. 两个模态分别按基因 z-score，CCA 通过细胞交叉矩阵 SVD 得到共享坐标。
5. 互近邻锚点按排名一致性过滤；每个 ATAC 细胞按锚点权重转移 RNA 细胞、
   细胞类型和完整交集基因表达。
6. 参照 ArchR `addGeneIntegrationMatrix()` 的收尾步骤，将锚点加权后的
   `LogNormalize` 预测值用 `expm1` 还原为计数尺度，再按每个 ATAC 细胞
   归一化到 `scale_to=10,000`，以 `NormCounts` 空间保存到
   `GeneIntegrationMatrix`。`uns["GeneIntegrationMatrix_params"]["output_space"]`
   记录为 `"norm_counts"`。

`group_list` 使用 ArchR 的 `{"ATAC": ..., "RNA": ...}` 结构；成员可以是细胞名，
也可以是 `group_atac` / `group_rna` 中的分组标签。约束整合时每个 ATAC 细胞
必须恰好归属一个 block，缺失或重叠会报错。

| 字段 | 内容 |
|---|---|
| `obsm[matrix_name]` | sparse CSR cells × genes 的 ArchR 对齐 `NormCounts` 预测表达 |
| `uns[f"{matrix_name}_names"]` | 与 `obsm` 列对齐的全部过滤后 RNA/ATAC 交集基因 |
| `uns[f"{matrix_name}_gene_ids"]` | RNA `var` 中的基因 ID（缺失时回退为基因名） |
| `uns[f"{matrix_name}_params"]` | `method`、CCA 维度、锚点 k、MAGIC `td`、block 数和种子 |
| `obs[name_cell]` / `obs[name_group]` / `obs[name_score]` | 匹配细胞、加权类型和最大类型权重 |

当前 PBMC RNA 参考有 20,729 个基因，经过 GeneScore gene universe 过滤后，
当前真实数据的 GIM 输出为 16,287 个基因；如果输入 RNA 使用 60k 全 GENCODE
feature 表，也会先与过滤后的 GeneScore intersection，而不是保留全部 60k。

GIM 使用与 GeneScoreMatrix 相同的 `obsm` + `uns` 约定，因此可直接用于
`plot_embedding_comparison()`、`get_marker_features(..., use_matrix="GeneIntegrationMatrix")`
以及 H5AD 往返保存。

## 8. Motif、footprint 与调控 API

### 8.1 基因与 motif 注释

```python
from pyguanaco import (
    add_motif_annotations,
    attach_gene_annotation,
    attach_motif_positions,
    load_gtf_genes,
    load_motif_database,
)

genes = load_gtf_genes(
    "../ArchPy/genome/gencode.v38.annotation.gtf",
    genes=["CEBPA", "GATA1", "SPI1", "PAX5", "IRF4"],
)
attach_gene_annotation(
    atac_adata,
    "../ArchPy/genome/gencode.v38.annotation.gtf",
    genes=genes,
    genome_fasta="../ArchPy/genome/GRCh38.p13.genome.fa",
)

add_motif_annotations(
    atac_adata,
    motif_set="cisbp",
    species="human",
    name="Motif",
    genome_fasta="../ArchPy/genome/GRCh38.p13.genome.fa",
    cut_off=1e-4,
)
```

`load_motif_database()` 返回 `PWMatrix` 列表；`add_motif_annotations()` 扫描峰序列
并写入 `varm["Motif_matches"]` 和 `uns["Motif_motif_names"]`。

### 8.2 背景峰与 motif deviation

```python
from pyguanaco import (
    add_bgd_peaks,
    add_deviations_matrix,
    get_motif_deviations,
    plot_var_deviations,
)
from pyguanaco.footprinting import get_var_deviations

add_bgd_peaks(
    atac_adata,
    genome_fasta="../ArchPy/genome/GRCh38.p13.genome.fa",
    n_iterations=50,
    seed=1,
)
add_deviations_matrix(
    atac_adata,
    peak_annotation="Motif",
    matrix_name="MotifMatrix",
)
z = get_motif_deviations(atac_adata, assay="z")
variable = get_var_deviations(
    atac_adata,
    name="MotifMatrix",
    plot=False,
)
variability_fig = plot_var_deviations(variable, n=20)
```

| API | 输出 |
|---|---|
| `add_bgd_peaks` | `uns["background_peaks"]` |
| `add_deviations_matrix` | `obsm["MotifMatrix_z"]`、`MotifMatrix_deviations` |
| `get_motif_deviations` | cells × motifs DataFrame |
| `get_var_deviations` | motif 方差排行表 |

![motif activity 点图](docs/assets/atac-motif-dotplot.png)

*motif activity 点图，数据来自 [`output/atac/de_plots/motif_cluster_means.csv`](output/atac/de_plots/motif_cluster_means.csv)。*

### 8.3 Motif 富集

```python
from pyguanaco.footprinting import (
    motif_group_enrichment,
    peak_anno_enrichment,
)
from pyguanaco import (
    plot_enrich_heatmap,
    plot_enrichment_scatter,
    plot_motif_enrich_heatmap,
)

enrichment = motif_group_enrichment(
    atac_adata,
    groupby="Clusters",
    peak_annotation="Motif",
    fdr_cutoff=0.1,
    mean_diff=0.1,
)

heatmap = plot_motif_enrich_heatmap(
    enrichment,
    n=20,
    cut_off=2.0,
    label_rows=True,
)
scatter = plot_enrichment_scatter(
    enrichment,
    group="1",
    top_n=15,
)
```

`motif_group_enrichment()` 返回 `motif_names`、`groups` 和 assays；
`peak_anno_enrichment()` 可直接接收 `get_marker_features()` 的结果字典。

| 富集绘图 API | 用途 |
|---|---|
| `plot_motif_enrich_heatmap` | motif × cluster 的 `-log10(FDR)` 热图 |
| `plot_enrichment_scatter` | 单个 cluster 的富集排名散点 |
| `plot_enrich_heatmap` | 任意 group × motif 数值表的聚类热图 |

### 8.4 Footprint 与 Tn5 bias

```python
from pyguanaco.footprinting import (
    add_footprints,
    get_footprints,
    normalize_footprints,
    plotFootprints,
)

add_footprints(
    atac_adata,
    motifs=["CEBPA", "GATA1", "SPI1"],
    group_by="Clusters",
    flank=250,
    bin_size=1,
    normalization="Subtract",
    flank_norm=50,
    use_index=True,
    threads=4,
)

footprints = get_footprints(atac_adata)
figure = plotFootprints(atac_adata, motifs=["CEBPA", "GATA1", "SPI1"])
```

![motif footprint 与 Tn5 bias 校正结果](docs/assets/atac-motif-footprints.png)

*图展示 `raw`、`bias` 和 `normalized` footprint。数值结果保存在
[`output/atac/motif_footprints.csv`](output/atac/motif_footprints.csv) 和 H5AD
`uns["Footprints_*"]` 中。*

性能相关参数：

| 参数 | 默认值 | 作用 |
|---|---|---|
| `use_index` | `True` | 优先使用 BGZF/Tabix 区域索引；不可用时自动回退流式扫描 |
| `threads` | `None` | dense motif 窗口查询线程数；`None` 时自动使用最多 4 线程 |
| `cache_dir` | `None` | genome k-mer 缓存目录；默认 `$PYGUANACO_CACHE_DIR` 或 `~/.cache/pyguanaco` |

可用 `ensure_fragment_index("fragments.tsv.gz")` 提前构建 `.tbi`。browser track、
TSS enrichment 和 footprint 共享同一索引读取层；缓存键包含 FASTA 路径、大小、
mtime、染色体和 k 值，genome 更新后缓存自动失效。

### 8.5 基因组轨道与片段 QC

```python
from pyguanaco import (
    plot_browser_track,
    plot_fragment_sizes,
    plot_tss_enrichment,
)

track = plot_browser_track(
    atac_adata,
    region="chr19:33252533-33352533",
    group_by="Clusters",
    plot_summary=("bulkTrack", "featureTrack", "loopTrack", "geneTrack"),
    tile_size=250,
    max_cells=500,
    min_cells=25,
    use_groups=["CD4_T", "CD14_Mono", "B"],
)
fragment_sizes = plot_fragment_sizes(atac_adata, group_by="Clusters")
tss_enrichment = plot_tss_enrichment(
    atac_adata,
    group_by="Clusters",
    flank=2000,
    norm=100,
)
```

| API | 返回 | 说明 |
|---|---|---|
| `plot_fragment_sizes(..., return_df=True)` | DataFrame | 按 group 汇总片段长度分布 |
| `plot_tss_enrichment(..., return_df=True)` | DataFrame | 按 group 汇总 TSS 周围归一化信号 |
| `plot_atac_qc_scatter` | Plotly Figure | `log10(nFrags)` vs TSS enrichment 密度散点和阈值 |
| `plot_atac_qc_distributions` | Plotly Figure | 各 QC 指标 Pass/Fail 分布与阈值 |
| `plot_atac_qc_summary` | Plotly Figure / DataFrame | 按 sample/group 统计通过数量与通过率 |
| `plot_browser_track` | Figure 或 `{symbol: Figure}` | ArchR 风格 bulk/sc/feature/loop/gene 轨道 |
| `plot_track` | Plotly Figure 或 IGV 包装器 | `mode="static"` 或 `mode="interactive"` |

![CEBPA 位点基因组轨道](docs/assets/atac-track.png)

*图快照由 `plot_track` 生成，展示静态峰热图、motif 位点和基因模型；
`plot_browser_track` 返回原生 Plotly 的 bulk/sc coverage、feature、loop 和
gene 多轨布局。*

`plot_browser_track()` 的轨道参数：

| 参数 | 作用 |
|---|---|
| `bulkTrack` | 从 fragments 流式读取 Tn5 端点并分箱；按 group 聚合、抽样和归一化 |
| `scTrack` | 每组最多 `sc_cells_max` 个细胞的二值 tile 热图，`sc_tile_size` 控制间隙 |
| `featureTrack` | 默认显示 peaks，也可传 DataFrame、BED 或 `{组名: intervals}` |
| `loopTrack` | 自动读取过滤后的 `uns["co_accessibility"]`；支持 `loops="peak2gene"` / `"both"` |
| `geneTrack` | 从 GTF/`uns["gene_annotation"]` 绘制 gene body、exon 和链方向 |
| `highlight` | 在所有主轨道上绘制半透明高亮区间 |
| `gene_symbol` + `use_matrix` | 根据 TSS ± upstream/downstream 定位，并在右侧附加分组分布面板 |

`bulkTrack` 的 `norm_method` 支持 `ReadsInTSS`、`ReadsInPromoter`、`NFrags`、
`nCells` 和 `none`；`ReadsInTSS` 会优先使用同名列，其次兼容 10x 常见的
`TSS_fragments`。

### 8.6 Motif PWM、序列 logo 与位点查询

```python
from pyguanaco import (
    attach_motif_positions,
    get_matches,
    get_peak_annotation,
    plot_sequence_logo,
    query_motifs_in_peaks,
)
from pyguanaco.footprinting import get_motif_pwm_matrix

matches = get_matches(atac_adata, name="Motif")
annotation = get_peak_annotation(atac_adata, "Motif")
pwm = get_motif_pwm_matrix(atac_adata, "CEBPA_1", name="Motif")
logo = plot_sequence_logo(pwm, motif_name="CEBPA_1")

hits = query_motifs_in_peaks(
    atac_adata,
    peaks=atac_adata.var_names[:20],
    name="Motif",
)
attach_motif_positions(
    atac_adata,
    motifs=["CEBPA", "SPI1"],
    name="Motif",
)
```

| API | 返回/写入 |
|---|---|
| `get_matches` | peak × motif 稀疏匹配矩阵 |
| `get_peak_annotation` | motif 名称、ID、参数、TF 名称 |
| `get_motif_pwms` / `get_motif_pwm_matrix` | `PWMatrix` 或用于 logo 的矩阵 |
| `query_motifs_in_peaks` | 指定 peak/motif 的位点表 |
| `attach_motif_positions` | 将 motif 位点写入 `uns`，供轨道图使用 |

## 9. Peak→gene、Co-accessibility 与 Positive TF

### 9.1 Peak 注释

```python
from pyguanaco.footprinting import annotate_peak_genes, annotate_peak_table

peak_genes = annotate_peak_genes(
    atac_adata,
    peaks=["chr9:107487151-107490633"],
    max_dist=100_000,
    max_genes=3,
)

peak_table = annotate_peak_table(
    atac_adata,
    peak_table,
    peak_column="name",
    gene_column="gene",
)
```

优先级为：peak 与 gene body/promoter 重叠的基因 → summit 附近基因 → 
`adata.var["nearest_gene"]` 回退。多个基因以 `;` 连接。

```text
chr9:107487151-107490633 → KLF4
```

### 9.2 Peak–gene 相关与 co-accessibility

```python
from pyguanaco import (
    add_co_accessibility,
    add_peak2gene_links,
    get_co_accessibility,
    get_peak2gene_links,
    plot_peak2gene_group_heatmap,
    plot_peak2gene_heatmap,
)

add_peak2gene_links(
    atac_adata,
    use_matrix="GeneIntegrationMatrix",
    reduced_dims="X_lsi",
    max_dist=250_000,
)
links = get_peak2gene_links(
    atac_adata,
    cor_cutoff=0.45,
    fdr_cutoff=1e-4,
    var_cutoff_atac=0.25,
    var_cutoff_rna=0.25,
)
peak2gene_fig = plot_peak2gene_heatmap(links)

group_fig = plot_peak2gene_group_heatmap(
    atac_adata,
    group_by="Clusters",
    cor_cutoff=0.45,
    fdr_cutoff=1e-4,
    k=25,
    label_genes=3,
)
# 保存画图矩阵，同时保留完整排序矩阵用于二次分析
group_matrices = plot_peak2gene_group_heatmap(
    atac_adata,
    group_by="Clusters",
    k=25,
    label_genes=3,
    return_matrices=True,
)
group_bundle = atac_adata.uns["peak2gene_group_heatmap"]

add_co_accessibility(
    atac_adata,
    reduced_dims="X_lsi",
    cor_cutoff=0.75,
    k=100,
    knn_iteration=500,
    overlap_cutoff=0.8,
    max_dist=100_000,
)
coaccess = get_co_accessibility(atac_adata, cor_cutoff=0.5)

from pyguanaco import plot_browser_track

browser_coaccess = plot_browser_track(
    atac_adata,
    region="chr19:33250000-33350000",
    loops="co_accessibility",
)
browser_both = plot_browser_track(
    atac_adata,
    region="chr19:33250000-33350000",
    loops="both",
)
```

两类关联默认使用 KNN metacell、group-sum 深度归一化和 ArchR 过滤阈值。
`co2p2g_atac.py` 可独立运行真实数据测试：

```bash
.venv/bin/python co2p2g_atac.py \
  --output-dir output/atac/co2p2g \
  --figure-format html \
  --force
```

脚本生成过滤后的 `co_accessibility.csv`、`peak2gene_links.csv`、browser track、
peak-to-gene heatmap、ArchR 风格 group heatmap、`co2p2g_atac.h5ad` 和
`co2p2g_manifest.json`。

`plot_peak2gene_group_heatmap()` 的默认 `label_genes=3` 会在每个 KMeans
block 的独立 “Primary genes” 列展示主要 gene。选择规则为 block 内
`n_links` 降序、最高 correlation 降序、gene 名自然排序；hover 可查看代表
peak、link 数与 correlation。`return_matrices=True` 返回完整排序矩阵及
`gene_labels` DataFrame；默认绘图会在 `adata.uns["peak2gene_group_heatmap"]`
保存实际显示的降采样矩阵，可直接写入并重新读取 H5AD。

| Group heatmap 保存项 | 内容 |
|---|---|
| `ATAC` / `RNA` | 实际显示的 ATAC、RNA 行 z-score 矩阵 |
| `kmeans_id` | 与矩阵行对应的 KMeans block |
| `column_groups` / `group_names` | 与矩阵列对应的 metacell 分组 |
| `block_gene*` | block 的主要 gene、link 数、最高 correlation、代表 peak 与 FDR |

![Co-accessibility browser track](docs/assets/atac-coaccessibility-browser.png)

*`plot_browser_track(..., loops="co_accessibility")`：Co-accessibility loops 与
bulk coverage、peak feature 和 GTF gene track 同步绘制。*

![Peak-to-gene browser track](docs/assets/atac-peak2gene-browser.png)

*`plot_browser_track(..., loops="peak2gene")`：peak summit 到 gene TSS 的
Peak2GeneLinkage loops；可使用 `loops="both"` 同时显示两类 loop。*

| 真实数据输出 | 结果 |
|---|---:|
| Co-accessibility 候选峰对 | 412,975 |
| Co-accessibility loops | 46,753 |
| Peak2Gene 候选对 | 407,844 |
| Peak2Gene links | 11,580 |
| KNN metacells | 484 |
| 使用 LSI 维度 | 30 |
| Co-accessibility 输出 | [co_accessibility.csv](output/atac/co2p2g/co_accessibility.csv) |
| Peak2Gene 输出 | [peak2gene_links.csv](output/atac/co2p2g/peak2gene_links.csv) |
| Group heatmap 矩阵 | [peak2gene_group_heatmap_matrices.npz](output/atac/co2p2g/peak2gene_group_heatmap_matrices.npz) |
| Group heatmap gene 表 | [peak2gene_group_heatmap_gene_labels.csv](output/atac/co2p2g/peak2gene_group_heatmap_gene_labels.csv) |
| 运行汇总 | [co2p2g_manifest.json](output/atac/co2p2g/co2p2g_manifest.json) |

### 9.2.1 Peak2GO 代谢 GO 富集

`pyguanaco.enrich` 使用内置 `msigmetabolismdb` 完成 peak set →
gene 调控层 → 代谢 GO/通路富集。所有算法均为 Python 实现，不依赖 ArchPy、
ArchR 或 R 包。统一入口通过 `method` 选择三种路线。

#### 9.2.1.1 API 汇总

| API | 参数要点 | 返回值 / 输出 |
|---|---|---|
| `GeneSetCollection` | `species`、`categories`、`terms`、`members`、`genes`、`manifest` | 带成员映射和审计信息的只读集合 |
| `load_msigmetabolismdb` | `database_dir`、`species="auto"`、`categories`、`adata`、`min_size`、`max_size` | `GeneSetCollection`；支持内置库、原始目录、GMT/JSON |
| `gene_sets_from_mapping` | `{term: [genes]}`、`species`、`collection`、`min_size`、`max_size` | `GeneSetCollection` |
| `run_peak2go_enrichment` | `peaks`、`peak_scores`、`group_by`、`groups`、`method`、`gene_sets`、fragment/network 参数 | enrichment、gene scores、module、pathway activity、参数 |
| `get_peak2go_results` | `adata`、`name="Peak2GO"` | 从 `uns` / `obsm` 重建的结果字典 |
| `plot_peak2go_enrichment` | result / DataFrame / AnnData、`n`、`group`、`module` | Plotly dot/effect `Figure` |
| `plot_peak2go_pathway_activity` | AnnData、`group_by`、`top_n`、`max_cells` | Plotly pathway activity 热图 |

`run_peak2go_enrichment()` 的 `peaks` 支持以下常用输入：

| 输入 | 处理方式 |
|---|---|
| `["chr1:1000-1200", ...]` | peak 名列表；用各 peak 的平均归一化可及性作为权重 |
| `[10, 25, 93]` | peak 位置索引 |
| `numpy.ndarray(bool)` / `pandas.Series(bool)` | Boolean mask |
| `{"chr1:1000-1200": 3.2, ...}` | peak → 显式 score |
| `{"T cells": {"chr1:...": 3.2}, ...}` | 多 group peak set，一次完成分组富集 |

#### 9.2.1.2 数据库与自定义 gene set

```python
from pyguanaco import (
    gene_sets_from_mapping,
    load_msigmetabolismdb,
)

database = load_msigmetabolismdb(
    species="auto",                    # 可从 adata.uns["genome"] 推断
    categories=("BP", "KEGG", "REACTOME"),
    adata=atac_adata,
    min_size=5,
    max_size=500,
)
print(database.summary())
print(database.terms.head())
print(database.get("KEGG:00010"))

custom = gene_sets_from_mapping(
    {
        "TCR signaling": ["CD3D", "CD3E", "LCK", "ZAP70"],
        "B cell identity": ["MS4A1", "CD79A", "CD79B"],
    },
    collection="MY_PATHWAYS",
)
```

human 内置库含 BP、CC、MF、KEGG、REACTOME 五类 5,402 个 term 和
18,067 个唯一基因；mouse 有 4,075 个 term，但没有 KEGG，显式请求 KEGG
会返回明确错误。预处理脚本默认把仓库根目录的 `msigmetabolismdb/` 压缩为
`src/pyguanaco/enrich/data/msigmetabolismdb.json.gz`。

#### 9.2.1.3 直接输入 peak set

不经过 marker 差异分析时，可直接传入已有 peak 列表；这是做单 peak set
富集、候选 enhancer 列表或外部 peak 集合比较的推荐方式：

```python
from pyguanaco import run_peak2go_enrichment

result = run_peak2go_enrichment(
    atac_adata,
    peaks=[
        "chr9:107487151-107490633",
        "chr8:11491811-11493712",
        "chr19:2680790-2682024",
    ],
    method="BAG-Peak2GO",
    categories=("BP", "KEGG", "REACTOME"),
    use_fragment_background=True,
    fragment_threads=4,
)
```

若库中没有这些 peak 的归一化 access score，函数会自动使用该 peak 在所有
细胞中的平均归一化可及性；也可以传 `peaks={peak: score}` 或
`peak_scores={peak: score}` 显式指定分数。自定义数据库可同时通过
`gene_sets=custom` 传入。

#### 9.2.1.4 分组富集

按 `adata.obs["Clusters"]` 分组、自动选择每个 group 的 top peak：

```python
from pyguanaco import (
    get_peak2go_results,
    plot_peak2go_enrichment,
    plot_peak2go_pathway_activity,
    run_peak2go_enrichment,
)

result = run_peak2go_enrichment(
    atac_adata,
    group_by="Clusters",
    groups=["1", "2", "3", "4", "5", "6", "7", "8"],
    method="BAG-Peak2GO",
    n_top_peaks=100,
    n_permutations=100,
    fragment_threads=4,
)
stored = get_peak2go_results(atac_adata)
enrichment_fig = plot_peak2go_enrichment(result, n=20)
activity_fig = plot_peak2go_pathway_activity(
    atac_adata,
    group_by="Clusters",
    top_n=25,
)
```

| `method` | 计算路线 |
|---|---|
| `BAG-Peak2GO` | Fragment 背景可靠性 + PeakMatrix + 度归一化 peak→gene + RA-GSEA |
| `Module-Peak2GO` | KMeans 共调控 peak modules → module gene score → GO |
| `TF-mediated` | 复用 motif matches / PositiveTFRegulators，生成 TF 支持的候选调控 |

#### 9.2.1.5 返回值与 AnnData 字段

| 位置 | 字段 | 内容 |
|---|---|---|
| 返回值 / `adata.uns` | `enrichment` | term × program 的 enrichment 表 |
| 返回值 | `gene_scores` | gene × program 的 regulatory score |
| 返回值 / `adata.uns` | `module_membership` | Module 路线的 peak → module 归属 |
| 返回值 / `obsm` | `pathway_activity` | cell × selected pathway 活性 |
| `obsm` | `Peak2GOPathwayActivity` | 单细胞 pathway activity 数值矩阵 |
| `uns` | `Peak2GOPathway_names` | activity 矩阵的 pathway 名称 |
| 返回值 | `network` | `return_network=True` 时的 peak→gene edge 表 |
| `uns` | `params`、`database` | 参数、fragment 摘要、物种和 term/基因统计 |

Fragment 背景读取复用现有 `FragmentIndex` / `iter_fragment_regions()`：有
`.tbi` 时优先 Tabix 区域查询，不会触发全文件扫描。完整公式和限制见
[`peak2go.md`](peak2go.md)。

#### 9.2.1.6 批量 marker-peak 脚本

```bash
.venv/bin/python peak_enrich_go.py \
  --input output/atac/co2p2g/co2p2g_atac.h5ad \
  --output-dir output/atac/enrich \
  --groupby Clusters \
  --n-peaks 100 \
  --n-modules 3 \
  --n-permutations 100 \
  --figure-format png
```

脚本自动完成 peak marker 差异分析、每组 top 100 选峰、三方法富集、方法
比较、图表保存、H5AD 写出和 manifest 生成；结果结构见
[`peak2go.md`](peak2go.md)。

本次真实数据运行摘要：

| 指标 | 结果 |
|---|---:|
| 输入 | 5,159 cells × 67,315 peaks |
| 分组选峰 | 8 个 cluster，每组 100 个，共 800 个 |
| 数据库与检验 | human 5,402 terms，5,207 个 term 实际检验 |
| BAG | 41,656 行，最小 FDR 0.1514，显著 term 0 |
| Module | 114,554 行，最小 FDR 0.0908，显著 term 0 |
| TF-mediated | 41,656 行，最小 FDR 0.1072，显著 term 0 |
| BAG vs TF | top-20 Jaccard 0.25–0.90；NES Spearman 0.79–0.94 |
| BAG vs Module | top-20 Jaccard 0.00–0.18；NES Spearman -0.02–0.61 |
| 运行时间 | 425.9 秒 |

`显著 term` 按 `FDR ≤ 0.05` 计。该真实数据测试每组只有 100 个 peak 且
使用 100 次 permutation，因此未检出显著 term；不能据此推断这些代谢通路
在生物学上不存在，增加 peak 数或置换次数后可重新检验。

![Peak2GO marker peaks](docs/assets/atac-peak2go-markers-top20.png)

![BAG-Peak2GO dotplot](docs/assets/atac-peak2go-bag-dotplot.png)

![Module-Peak2GO dotplot](docs/assets/atac-peak2go-module-dotplot.png)

![TF-mediated Peak2GO dotplot](docs/assets/atac-peak2go-tf-dotplot.png)

![Peak2GO 方法比较](docs/assets/atac-peak2go-method-comparison.png)

对应表格与图：

| 结果 | 文件 |
|---|---|
| 每组 marker 摘要 | [`peak_markers_summary.csv`](output/atac/enrich/peak_markers_summary.csv) |
| top 800 peaks | [`peak_markers_top100.csv`](output/atac/enrich/peak_markers_top100.csv) |
| BAG 富集 | [`enrichment_bag.csv`](output/atac/enrich/enrichment_bag.csv) |
| Module 富集 | [`enrichment_module.csv`](output/atac/enrich/enrichment_module.csv) |
| TF 富集 | [`enrichment_tf.csv`](output/atac/enrich/enrichment_tf.csv) |
| 三方法比较 | [`method_comparison.csv`](output/atac/enrich/method_comparison.csv) |
| top-term 对比 | [`top_terms_comparison.csv`](output/atac/enrich/top_terms_comparison.csv) |
| 运行 manifest | [`peak_enrich_go_manifest.json`](output/atac/enrich/peak_enrich_go_manifest.json) |

### 9.3 Positive TF-Regulator

```python
from pyguanaco.footprinting import (
    correlate_matrices,
    get_group_se,
    get_positive_tf_regulators,
    identify_positive_tf_regulators,
)
from pyguanaco import plot_tf_regulators

se_motif = get_group_se(atac_adata, "MotifMatrix", "Clusters")
cor_gsm_mm = correlate_matrices(
    atac_adata,
    "GeneScoreMatrix",
    "MotifMatrix",
    groupby=None,
    reduced_dims="X_lsi",
    log2_norm1=True,
    log2_norm2=True,
)

result = identify_positive_tf_regulators(
    atac_adata,
    group_by="Clusters",
    reduced_dims="X_lsi",
    gene_matrix="GeneScoreMatrix",
    motif_matrix="MotifMatrix",
)

positive = get_positive_tf_regulators(atac_adata, only_positive=True)
fig = plot_tf_regulators(atac_adata, x="neg_log10_padj")
```

算法与 ArchR 对齐：

1. `max_delta` 使用 `group_by` 的 cluster 均值；
2. 相关性使用 `reduced_dims` 上随机抽样、按 `overlap_cutoff` 去除重叠的 KNN
   metacell；
3. `correlate_matrices` 默认使用 Bonferroni 校正；
4. 按 `|cor|` 排序，每个 TF 只保留绝对相关性最大的 motif variant；
5. 同时满足 `cor > 0.5`、`padj < 0.01`、`max_delta > quantile(0.75)` 才标记为
   `YES`。

`correlate_matrices()` 返回 motif-variant 级结果；上述第 4 步使
`identify_positive_tf_regulators()` 返回 TF 级判定。新版缓存会记录 motif/gene
矩阵摘要与全部参数；矩阵、motif 列表或阈值变化后，即使不传 `force=True`
也会自动重算。需要检查所有 variant 时使用 `cor_gsm_mm`，不要把 Positive TF
表当成 motif-variant 全表。

仓库中保留的旧版 curated-panel Positive TF 结果（8 个 TF）：

| TF | Motif | Gene | cor | Bonferroni padj | maxDelta | TFRegulator |
|---|---|---|---:|---:|---:|---|
| CEBPA | CEBPA_1 | CEBPA | 0.8401 | 9.41e-89 | 3.583 | YES |
| SPI1 | SPI1_2 | SPI1 | 0.6911 | 2.73e-47 | 3.199 | YES |
| PAX5 | PAX5_1 | PAX5 | 0.6068 | 1.59e-33 | 0.750 | NO |
| IRF4 | IRF4_2 | IRF4 | 0.3480 | 1.69e-09 | 1.062 | NO |

![Positive TF 相关性与 maxDelta 散点图](docs/assets/positive-tf-regulators.png)

![Positive TF 火山图](docs/assets/positive-tf-regulators-volcano.png)

`plot_tf_regulators()` 只对 `YES` 绘制直接文字标注：

```text
CEBPA_1
```

默认使用 motif variant 名（`label_column="motif"`），不再附加 TF 或 gene 名称；
可通过 `label_column="tf"` 改为 TF 名。标注会自动在数据点周围选择不重叠位置，
并保留所有 YES 标签。`x="cor"` 的竖直虚线位于 `0.0`，火山图仍使用
`padj_threshold` 对应的 `-log10(FDR)` 参考线。

完整结果见
[`output/atac/de_plots/positive_tf_regulators.csv`](output/atac/de_plots/positive_tf_regulators.csv)。

## 10. scATAC 降维、聚类与轨迹

```python
from pyguanaco.clustering import add_clusters
from pyguanaco.reduction import add_harmony, add_iterative_lsi, add_umap
from pyguanaco.trajectory import (
    add_trajectory,
    get_trajectory,
    plot_trajectory,
    plot_trajectory_heatmap,
)

add_iterative_lsi(
    atac_adata,
    use_matrix="PeakMatrix",
    name="IterativeLSI",
    iterations=2,
    var_features=25_000,
)
add_harmony(
    atac_adata,
    reduced_dims="IterativeLSI",
    group_by="Sample",
    name="Harmony",
)
add_umap(
    atac_adata,
    reduced_dims="Harmony",
    name="UMAP",
)
add_clusters(
    atac_adata,
    reduced_dims="Harmony",
    name="Clusters",
)

add_trajectory(
    atac_adata,
    name="Trajectory",
    trajectory=["C1", "C2", "C3"],
    group_by="Clusters",
    embedding="X_umap",
)

traj = get_trajectory(
    atac_adata,
    name="Trajectory",
    use_matrix="MotifMatrix",
)
embedding_fig = plot_trajectory(
    atac_adata,
    trajectory="Trajectory",
    embedding="X_umap",
)
heatmap_fig = plot_trajectory_heatmap(traj, max_bins=100)
```

`add_iterative_lsi()` 的默认流程与 ArchR `addIterativeLSI` 对齐：TF-IDF method 2、
25,000 个 `top` 特征、2 次迭代、离群细胞过滤与投影、row-wise `scaleDims`、
深度相关维度过滤和纯 Python SNN/Louvain 迭代聚类。`add_umap()` 默认使用
40 个邻域、`min_dist=0.4` 和 cosine 距离，并继承 LSI 的 `scaleDims` 与
`corCutOff` 设置。

在 `pipeline_atac.py` 中，`X_lsi` 或 `X_umap` 缺失时自动计算；传入 `--force`
会强制重算两者。旧版 `PipelineLSI` 和 `X_pipeline_umap` 不再生成，读取旧 H5AD
时会从输出对象中清理。

![轨迹嵌入与 CEBPA motif 曲线](docs/assets/atac-trajectory-embedding.png)

*图片来自完整 `pipeline_atac.py`，该流程将 `PipelineTrajectory` 映射到
`X_umap`。对上例而言，`plot_trajectory()` 会把 `Trajectory` 映射到
`X_umap` 并绘制 motif 沿 pseudotime 的平滑曲线。*

![motif 轨迹热图](docs/assets/atac-trajectory-heatmap.png)

*`plot_trajectory_heatmap()` 将每个特征的 pseudotime 轨迹分成 bins 并排序。*

| 函数 | 写入字段 |
|---|---|
| `add_iterative_lsi` | `obsm[name]`、`uns["<name>_params"]` |
| `add_harmony` | `obsm[name]` |
| `add_umap` / `add_tsne` | `obsm["X_umap"]` / `obsm["X_tsne"]` |
| `add_clusters` | `obs[name]`，分类类型 |
| `add_trajectory` | `obs[name]`、`uns["<name>_trajectory_*"]` |
| `get_trajectory` | `TrajectoryMatrix` |

## 11. 组合、报告与导出

```python
from pyguanaco import (
    build_report,
    export_stats,
    save,
    stack,
    write_report,
)

combined = stack(
    [dot_fig, embedding_fig, violin_fig, heatmap_fig],
    ncols=2,
    title="pyGuanaco overview",
)

save(combined, "output/overview.png", format="png")
save(combined, "output/overview.html", format="html")

html = build_report(
    {"dot": dot_fig, "embedding": embedding_fig},
    title="pyGuanaco report",
)
write_report(
    "output/report.png",
    {"dot": dot_fig, "embedding": embedding_fig},
    title="pyGuanaco report",
    stat_results=[result],
)
export_stats([result], "output/statistics.json")
```

| API | 返回/输出 |
|---|---|
| `stack(figures, ncols=2)` | 合成后的 Plotly Figure |
| `build_report(figures)` | 可保存的 HTML 报告字符串 |
| `write_report(path, figures)` | 按后缀写 HTML/PNG 报告，返回 `Path` |
| `save(fig, path, format=...)` | 写出 SVG/PNG/PDF/HTML |
| `export_stats(results, path)` | JSON 统计审计文件 |

静态 SVG/PNG/PDF 导出需要可用的 Kaleido 与 Chromium/Chrome。HTML 导出不依赖
浏览器。若浏览器不在默认 PATH 中，可设置 `BROWSER_PATH=/path/to/chrome`
再运行导出。

## 12. 配色与主题

```python
from pyguanaco import (
    apply_plotly_theme,
    continuous_cmap,
    continuous_palette,
    get_cmap,
    get_discrete_colors,
    list_colormaps,
)

print(list_colormaps())
colors = get_discrete_colors("stallion", n=8)
stops = continuous_palette("solarExtra")
cmap = continuous_cmap("solarExtra")
apply_plotly_theme(fig, base_size=10, grid=False)
```

| 类型 | 默认/常用值 |
|---|---|
| 离散色板 | `stallion` |
| 连续色板 | `solarExtra`、`blueYellow`、`comet`、`greyMagma` |
| z-score 发散色图 | `pyguanaco_zscore` |
| 主题 | 白底、细坐标轴、无默认网格、统一字体 |

## 13. 主 API 覆盖清单

| 模块 | API |
|---|---|
| IO | `read_10x_atac`、`process_10x_atac`、`validate_atac_adata`、`save`、`export_stats` |
| QC | `add_atac_qc_metrics`、`get_atac_qc_metrics`、`flag_atac_qc`、`filter_atac_qc`、`summarize_atac_qc` |
| Enrich | `GeneSetCollection`、`gene_sets_from_mapping`、`load_msigmetabolismdb`、`run_peak2go_enrichment`、`get_peak2go_results`、`plot_peak2go_enrichment`、`plot_peak2go_pathway_activity` |
| 视图 | `SingleCellView`、`CellSelection` |
| 绘图 | `plot_embedding`、`plot_embedding_features`、`plot_embedding_comparison`、`plot_dot`、`plot_matrix`、`plot_violin`、`plot_groups`、`marker_heatmap`、`plot_marker_heatmap`、`plot_enrich_heatmap`、`plot_enrichment_scatter`、`plot_motif_enrich_heatmap`、`plot_peak2gene_heatmap`、`plot_peak2gene_group_heatmap`、`plot_tf_regulators`、`plot_var_deviations`、`plot_track`、`plot_browser_track`、`plot_atac_qc_scatter`、`plot_atac_qc_distributions`、`plot_atac_qc_summary`、`plot_fragment_sizes`、`plot_tss_enrichment`、`plot_sequence_logo` |
| 统计 | `run_test`、`pairwise_tests`、`StatResult` |
| 差异分析 | `get_marker_features`、`get_marker_genes` |
| 矩阵 | `add_gene_score_matrix`、`get_gene_scores`、`get_gene_names`、`get_gene_indices`、`color_by_gene_score`、`add_impute_weights`、`get_impute_weights`、`impute_matrix`、`impute_gene_scores`、`add_tile_matrix` |
| 跨平台整合 | `add_gene_integration_matrix`、`get_gene_integration_matrix` |
| Motif/注释 | `load_gtf_genes`、`attach_gene_annotation`、`load_motif_database`、`add_motif_annotations`、`add_bgd_peaks`、`add_deviations_matrix`、`get_motif_deviations`、`get_var_deviations`、`get_matches`、`get_peak_annotation`、`get_motif_pwms`、`get_motif_pwm_matrix`、`query_motifs_in_peaks`、`attach_motif_positions`、`motif_group_enrichment`、`peak_anno_enrichment` |
| Footprint | `add_footprints`、`normalize_footprints`、`get_footprints`、`plotFootprints` |
| 调控关联 | `annotate_peak_genes`、`annotate_peak_table`、`add_peak2gene_links`、`get_peak2gene_links`、`add_co_accessibility`、`get_co_accessibility`、`get_group_se`、`correlate_matrices`、`identify_positive_tf_regulators`、`get_positive_tf_regulators` |
| 降维/聚类/轨迹 | `add_iterative_lsi`、`add_harmony`、`add_opt_harmony`、`add_umap`、`add_tsne`、`add_clusters`、`add_trajectory`、`add_slingshot_trajectories`、`get_trajectory`、`correlate_trajectories`、`plot_trajectory`、`plot_trajectory_heatmap` |
| 组合导出 | `stack`、`build_report`、`write_report`、`save`、`export_stats` |

### 近期增加/修复 API 汇总

| API 范围 | 函数 | 结果字段 |
|---|---|---|
| 区域 fragment 读取 | `ensure_fragment_index`、`open_fragment_index`、`FragmentIndex.fetch`、`iter_fragment_regions` | 索引文件、区域过滤后的 fragments |
| ATAC QC | `add_atac_qc_metrics`、`flag_atac_qc`、`filter_atac_qc`、`summarize_atac_qc`、`plot_atac_qc_scatter`、`plot_atac_qc_distributions`、`plot_atac_qc_summary` | `obs`、`uns["ATAC_QC"]`、QC 表和图 |
| Peak2GO | `GeneSetCollection`、`gene_sets_from_mapping`、`load_msigmetabolismdb`、`run_peak2go_enrichment`、`get_peak2go_results`、`plot_peak2go_enrichment`、`plot_peak2go_pathway_activity`、`peak_enrich_go.py` | `uns["Peak2GO"]`、`Peak2GOPathwayActivity`、富集表和图 |
| ArchR LSI/UMAP | `add_iterative_lsi`、`add_umap`、`add_tsne` | `obsm[name]`、`*_params`、深度相关性和离群细胞 |
| 降维/聚类/轨迹 | `add_clusters`、`add_trajectory`、`add_slingshot_trajectories`、`get_trajectory` | `obs`、`uns`、`TrajectoryMatrix` |
| scATAC 矩阵 | `add_gene_score_matrix`、`add_impute_weights`、`get_impute_weights`、`impute_matrix` | `GeneScoreMatrix`、`MAGIC_weights`、imputed 矩阵 |
| 跨平台整合 | `add_gene_integration_matrix`、`get_gene_integration_matrix` | `GeneIntegrationMatrix`、`predictedCell`、`predictedGroup` |
| 调控关联 | `add_co_accessibility`、`get_co_accessibility`、`add_peak2gene_links`、`get_peak2gene_links` | `uns["co_accessibility"]`、`uns["peak2gene_links"]`、浏览器 loop 表 |
| Positive TF | `get_group_se`、`correlate_matrices`、`identify_positive_tf_regulators`、`get_positive_tf_regulators` | `PositiveTFRegulators`、TF–motif 相关表和火山图 |
| Motif/footprint | `add_motif_annotations`、`add_bgd_peaks`、`add_deviations_matrix`、`add_footprints`、`normalize_footprints`、`plot_footprints` | `MotifMatrix_z`、`Footprints`、Tn5 bias 参数 |
| 绘图与导出 | `plot_browser_track`、`plot_embedding_features`、`plot_embedding_comparison`、`plot_marker_heatmap`、`plot_peak2gene_heatmap` | Plotly `Figure`、HTML/PNG/SVG/PDF |

## 14. 常见输出文件

| 文件 | 产生方式 | 用途 |
|---|---|---|
| `peak_de_markers.csv` | `pipeline_atac.py` | peak DE 与 gene 注释 |
| `positive_tf_regulators.csv` | `pipeline_atac.py` | Positive TF 判定 |
| `motif_cluster_means.csv` | motif deviation | motif × cluster 均值 |
| `motif_footprints.csv` | `add_footprints` | raw/bias/normalized footprint |
| `trajectory_pseudotime.csv` | `add_trajectory` | 细胞 pseudotime |
| `trajectory_heatmap.csv` | `get_trajectory` | 特征 × pseudotime bins |
| `pipeline_lsi_variance.csv` | `pipeline_atac.py` | `X_lsi` 各维方差 |
| `pipeline_manifest.json` | pipeline | 参数、输入、输出和状态 |

## 15. 两个可直接改写的完整示例

### 15.1 RNA：marker + 嵌入 + 统计

```python
import anndata as ad
from pyguanaco import (
    SingleCellView,
    get_marker_features,
    get_marker_genes,
    marker_heatmap,
    plot_dot,
    plot_embedding,
    plot_violin,
)

adata = ad.read_h5ad("testdata/pbmc3k_refdata.h5ad", backed="r")
view = SingleCellView(adata, embedding_key="X_umap")

de = get_marker_features(
    adata,
    group_by="agg",
    use_matrix="X",
    test_method="wilcoxon",
    bias=[],
)
markers = get_marker_genes(de, "CD4_T", top_n=20)

dot = plot_dot(
    view,
    ["CD3D", "IL7R", "NKG7", "MS4A1", "CD14", "LYZ"],
    "agg",
    show_values=True,
)
embedding = plot_embedding(view, "agg")
violin = plot_violin(view, "CD3D", "agg", stats_mode="mode1")
heatmap = marker_heatmap(de, cut_off="FDR <= 0.05 & Log2FC >= 0.5")
```

### 15.2 ATAC：差异、motif、Positive TF 与轨迹

```python
import anndata as ad
from pyguanaco import (
    add_gene_score_matrix,
    get_marker_features,
    plot_tf_regulators,
)
from pyguanaco.clustering import add_clusters
from pyguanaco.footprinting import (
    add_bgd_peaks,
    add_deviations_matrix,
    add_motif_annotations,
    identify_positive_tf_regulators,
)
from pyguanaco.reduction import add_iterative_lsi, add_umap
from pyguanaco.trajectory import add_trajectory, get_trajectory, plot_trajectory, plot_trajectory_heatmap

adata = ad.read_h5ad("testdata/atac/UVR-17-Q-ATAC.h5ad")

add_iterative_lsi(adata, use_matrix="PeakMatrix", name="IterativeLSI")
add_umap(adata, reduced_dims="IterativeLSI", name="UMAP")
add_clusters(adata, reduced_dims="X_umap", name="Clusters")

peak_de = get_marker_features(
    adata,
    group_by="Clusters",
    use_matrix="PeakMatrix",
    bias=None,
)
add_motif_annotations(
    adata,
    motif_set="cisbp",
    species="human",
    name="Motif",
)
add_bgd_peaks(adata, n_iterations=50)
add_deviations_matrix(adata, peak_annotation="Motif")
add_gene_score_matrix(adata, use_matrix="PeakMatrix")

trajectory_groups = adata.obs["Clusters"].cat.categories[:3].tolist()
add_trajectory(
    adata,
    name="Trajectory",
    trajectory=trajectory_groups,
    group_by="Clusters",
    embedding="X_umap",
)
traj = get_trajectory(adata, name="Trajectory", use_matrix="MotifMatrix")
plot_trajectory(adata, trajectory="Trajectory", embedding="X_umap")
plot_trajectory_heatmap(traj)

tf = identify_positive_tf_regulators(
    adata,
    group_by="Clusters",
    reduced_dims="IterativeLSI",
)
plot_tf_regulators(adata, x="neg_log10_padj")
```
