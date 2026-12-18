# pyGuanaco

`pyguanaco` 把 GUANACO 中经过验证的单细胞可视化决策实现为
可组合、可测试的 Python 绘图原语：

- 感知校正的点图：默认 `sqrt` 点大小映射与按基因截断的 z-score 颜色；
- 共享数据契约：RNA 表达矩阵与 ATAC 峰矩阵共享细胞选择与元数据；
- 内联统计：Mann–Whitney、Kruskal–Wallis、分面检验、OLS、混合效应模型和伪批量回退；
- 色盲友好色图：3 个连续色图与 30 个稳定命名的离散色图；
- 静态基因组轨道：峰热图、基因结构和可选 motif 轨道；
- 组合与导出：Plotly 拼图、HTML 报告、交互式 HTML、SVG/PNG/PDF 和统计审计 JSON。

完整接口与实现约束见 [`design.md`](design.md)。

详细函数参数、返回字段和调用示例见 [`API_USAGE.md`](API_USAGE.md)。本 README
负责项目入口与完整工作流导览，`API_USAGE.md` 负责按任务查阅主要 API。

## 文档导航

| 文档 | 主要内容 |
|---|---|
| [README.md](README.md) | 安装、模块总览、运行流程、真实数据示例与结果说明 |
| [API_USAGE.md](API_USAGE.md) | 主要 API 的参数、返回值、AnnData 字段、图表与完整串联示例 |
| [design.md](design.md) | 数据契约、视觉决策和实现约束 |

## 模块与产出总览

| 模块 | 主要能力 | 主要输出 |
|---|---|---|
| `pyguanaco.plots` | 点图、矩阵图、嵌入图、小提琴图、热图、轨道图 | Plotly `Figure` |
| `pyguanaco.stats` | 非参数检验、OLS、混合效应、伪批量比较 | `StatResult`、JSON |
| `pyguanaco.de` | RNA/ATAC peak/motif 差异分析 | marker 表、统计 assay |
| `pyguanaco.matrices` | GeneScore、MAGIC 插补、TileMatrix | `obsm` / `obsp` |
| `pyguanaco.integration` | scATAC–scRNA CCA 对齐、锚点转移与伪表达谱 | `obsm["GeneIntegrationMatrix"]`、`obs` 预测标签 |
| `pyguanaco.footprinting` | motif 扫描、deviation、富集、footprint、peak→gene、Positive TF | `varm` / `obsm` / `uns` |
| `pyguanaco.reduction` | IterativeLSI、Harmony、UMAP、t-SNE | `obsm` |
| `pyguanaco.clustering` | 图聚类、marker 检测 | `obs`、marker 表 |
| `pyguanaco.trajectory` | 轨迹、pseudotime、轨迹热图 | `uns` / `obs`、Plotly 图 |
| `pyguanaco.io` | 10x ATAC 读取、验证、H5AD 转换 | AnnData / H5AD |
| `pyguanaco.qc` | ArchR 对齐 ATAC QC 指标、阈值过滤、分组汇总 | `obs`、`uns["ATAC_QC"]`、QC 表 |
| `pyguanaco.enrich` | Peak2GO、代谢 MSigDB、BAG/Module/TF 三路线 | `uns["Peak2GO"]`、`obsm`、富集表 |
| `pyguanaco.compose` | 拼图、报告、统计审计 | Plotly 图、HTML、JSON |

## API 增加与修复汇总

| 范围 | API / 脚本 | 状态 | 主要改动 |
|---|---|---|---|
| 片段索引与性能 | `ensure_fragment_index`、`open_fragment_index`、`FragmentIndex.fetch`、`iter_fragment_regions`、`genome_kmer_counts_cached` | 新增/修复 | 纯 Python BGZF/Tabix 区域查询、多区域 `tabix -R` C 后端、多线程、自动建索引、k-mer 磁盘缓存 |
| ArchR 降维 | `add_iterative_lsi`、`add_umap`、`add_tsne` | 修复/对齐 | TF-IDF、25,000 特征、2 次迭代、离群投影、KNN metacell、row-wise `scaleDims`、深度过滤、ArchR UMAP 默认参数 |
| scATAC 表达矩阵与插补 | `add_gene_score_matrix`、`add_impute_weights`、`get_impute_weights`、`impute_matrix`、`impute_gene_scores` | 新增/修复 | `GeneScoreMatrix`、`MAGIC_weights`、raw/imputed embedding 对比 |
| scATAC–scRNA 整合 | `add_gene_integration_matrix`、`get_gene_integration_matrix` | 新增 | 纯 Python CCA、锚点映射、`GeneIntegrationMatrix` 与预测标签 |
| 调控关联 | `add_co_accessibility`、`get_co_accessibility`、`add_peak2gene_links`、`get_peak2gene_links`、`get_group_se`、`correlate_matrices`、`identify_positive_tf_regulators` | 新增/修复 | ArchR 风格 metacell、group-sum 深度归一化、T 检验/BH FDR、方差分位、Positive TF 火山图标注 |
| Motif/footprint | `add_motif_annotations`、`add_bgd_peaks`、`add_deviations_matrix`、`add_footprints`、`normalize_footprints`、`plot_footprints` | 新增/修复 | Tn5 6-mer bias、`Subtract`/`Divide` 校正、区域化 fragment 读取 |
| 差异分析与绘图 | `get_marker_features`、`get_marker_genes`、`plot_marker_heatmap`、`plot_embedding_features`、`plot_embedding_comparison`、`plot_peak2gene_heatmap`、`plot_tf_regulators` | 修复/融合 | ArchPy 依赖移除，配色与主题统一为 pyGuanaco 风格，`n_top` 每组独立排序并在显著 marker 不足时补齐 |
| Browser track | `plot_browser_track`、`plot_track` | 修复/增强 | bulk/sc/feature/loop/gene 多轨，Tabix 区域读取，CoA/P2G loops 自动联动 |
| ATAC QC | `add_atac_qc_metrics`、`flag_atac_qc`、`filter_atac_qc`、`plot_atac_qc_scatter`、`plot_atac_qc_distributions`、`plot_atac_qc_summary` | 新增 | ArchR 对齐 TSS enrichment、nucleosome/promoter/blacklist ratio，流式/并行 fragment 扫描与 QC 图 |
| Peak2GO 富集 | `GeneSetCollection`、`gene_sets_from_mapping`、`load_msigmetabolismdb`、`run_peak2go_enrichment`、`get_peak2go_results`、`plot_peak2go_enrichment`、`plot_peak2go_pathway_activity`、`peak_enrich_go.py` | 新增 | 内置 human/mouse 代谢 GMT、fragment/Tabix 背景、度归一化 peak→gene、BAG/Module/TF 三路线、peak list/mapping 直入、单细胞通路活性与无重叠 dotplot |
| Pipeline 与测试脚本 | `process_10x_atac.py`、`pipeline_atac.py`、`plots_de_scatac.py`、`co2p2g_atac.py` | 新增/更新 | 统一 scATAC 流程、`X_lsi`/`X_umap` 的 `--force` 重算、移除 `PipelineLSI`/`X_pipeline_umap` |

> 下述配图来自仓库真实测试数据在当前流程下的运行结果；可复现的原始产物位于
> `output/`，文档使用的稳定快照位于
> [`docs/assets/`](docs/assets/README.md)。

## 环境

项目应使用仓库内的 `.venv`：

```bash
uv pip install --python .venv/bin/python -e ".[dev]"
```

可选依赖：

```bash
# MuData 与 DashBio 交互式轨道
uv pip install --python .venv/bin/python -e ".[interactive]"

# Kaleido 静态 SVG/PNG/PDF 导出
uv pip install --python .venv/bin/python -e ".[export]"

# UMAP、Harmony、Leiden 等可选 scATAC 依赖
uv pip install --python .venv/bin/python -e ".[atac]"
```

核心安装不会导入 Dash、DashBio、MuData 或 Kaleido。

## 快速开始

```python
import anndata as ad
from pyguanaco import CellSelection, SingleCellView, plot_dot, plot_embedding

adata = ad.read_h5ad("testdata/pbmc3k_refdata.h5ad", backed="r")
view = SingleCellView(adata)

dot = plot_dot(
    view,
    ["CD3D", "MS4A1", "NKG7", "LYZ"],
    "agg",
    dot_scale="sqrt",
    color_clip=2.5,
)

selection = CellSelection(["L1_AAACCCAGTGGAACAC"], label="example cell")
embedding = plot_embedding(view, "CD3D", selection=selection)
```

所有绘图函数都是纯函数并返回自包含的 `plotly.graph_objects.Figure`，
不会创建全局图形状态或 Dash 应用。

![RNA 分析总览：marker 点图、表达矩阵、细胞选择嵌入图和带统计标注的小提琴图](docs/assets/rna-overview.png)

*图 1：`pipeline_rna.py` 在 PBMC 测试数据上生成的 2×2 总览。完整单图见
[`output/rna/figures/`](output/rna/figures/)，数值表见
[`output/rna/group_summary.csv`](output/rna/group_summary.csv)。*

## 数据契约

`SingleCellView` 支持：

- `AnnData`（包括 `backed="r"`）；
- 带有 `mod`、根 `obs`/`obsm`/`uns` 的 MuData 风格对象；
- 含 `chrom`、`start`、`end` 峰坐标的 ATAC 数据；
- 根 `uns["genome"]` 或 ATAC `uns` 中的基因组配置。

`expression(genes)` 仅定位并读取请求的基因子集，不物化完整表达矩阵，且只缓存最近一次请求。

| 数据类型 | AnnData 字段 | 约定 |
|---|---|---|
| RNA 表达 | `X` / `layers` / `obsm` | cells × genes，基因名在 `var_names` 或矩阵名称元数据中 |
| ATAC 可及性 | `X` 或 `layers["PeakMatrix"]` | cells × peaks；`var` 含 `chrom/start/end` |
| Motif deviation | `obsm["MotifMatrix_z"]`、`obsm["MotifMatrix_deviations"]` | cells × motifs；名称在 `uns["MotifMatrix_names"]` |
| GeneScore | `obsm["GeneScoreMatrix"]` | cells × genes，推荐稀疏 CSR |
| MAGIC 插补 | `obsp["MAGIC_weights"]`、`obsm["GeneScoreMatrix_imputed"]` | 转移矩阵和插补矩阵分离保存，不覆盖 `X` |
| 跨平台整合 | `obsm["GeneIntegrationMatrix"]`、`obs["predictedGroup"]` | scRNA 锚点转移得到的 cells × genes 伪表达谱及预测标签 |
| 降维 | `obsm["IterativeLSI"]`、`X_lsi`、`X_umap`、`X_tsne` | cells × dimensions |
| 聚类 | `obs["Clusters"]` 等分类列 | 用于分组均值、统计和可视化 |
| 基因注释 | `uns["gene_annotation"]` | 含 `gene_name/chrom/start/end/strand/tss` |
| 峰-基因关联 | `uns["peak2gene_links"]` | peak、gene、correlation、FDR 等列 |
| Positive TF | `uns["PositiveTFRegulators"]` | TF、motif、gene、cor、padj、max_delta、状态 |

## 内联统计

```python
from pyguanaco import pairwise_tests, run_test

result = run_test(values, groups, mode="mode1")
model = run_test(
    data=obs_with_expression,
    formula="expression ~ C(group) + batch",
    mode="mode3",
)
comparisons = pairwise_tests(values, groups, correction="holm")
```

`mode1` 在两组时使用 Mann–Whitney U，多组时使用 Kruskal–Wallis；
`mode2` 对每个 facet 独立运行 `mode1`；`mode3` 使用 OLS；
`mode4` 使用混合效应模型。`pseudo_bulk=True` 时必须保留样本层级变化，
`StatResult.to_dict()` 可直接序列化为 JSON。

## 基因组轨道

```python
from pyguanaco import plot_browser_track, plot_track

# ArchR plotBrowserTrack 风格的 bulk/sc/feature/loop/gene 多轨图
browser = plot_browser_track(
    atac_adata,
    region="chr19:33252533-33352533",
    group_by="Clusters",
    plot_summary=("bulkTrack", "featureTrack", "geneTrack"),
    tile_size=250,
    min_cells=25,
)

# 兼容保留的静态峰热图；mode="interactive" 返回 IGV 包装器
static_fig = plot_track(view, "chr1:100000-200000", groupby="agg")
```

`plot_browser_track` 是纯 Plotly 实现：bulk 和 single-cell 轨道从 10x
`fragments.tsv.gz` 按基因组区域查询并分箱，`featureTrack` 接收 peak/interval，`loopTrack`
读取 co-accessibility，`geneTrack` 绘制 gene body、exon 与链方向箭头。指定
`gene_symbol` 与 `use_matrix` 时，会按 TSS 自动定位区域并在右侧附加预测表达
分布面板。多 `gene_symbol` 返回 `{symbol: Figure}`。

如果 fragments 旁存在 BGZF/Tabix 索引（`fragments.tsv.gz.tbi`），browser track
只读取视口区域；没有索引时会尝试用 `tabix`/`pysam` 构建一次，无法建立索引时
回退到流式完整扫描。也可提前执行：

```python
from pyguanaco import ensure_fragment_index

index_path = ensure_fragment_index("fragments.tsv.gz")
```

显式交互式 `plot_track` 模式返回 `IgvComponentWrapper`，不会创建 Dash 应用：

```python
wrapper = plot_track(
    view,
    "chr1:100000-200000",
    mode="interactive",
    tracks=my_igv_tracks,
)
component = wrapper.component
```

![CEBPA 位点的 ATAC 可及性、motif 位点和 GTF 基因结构轨道](docs/assets/atac-track.png)

*图 2：`plot_track(..., locus="chr19:33252533-33352533", groupby="Clusters")`
生成的静态峰热图轨道快照。上层为 cluster 级峰可及性 z-score，中层为 motif
位点，下层为 GTF 基因模型；`plot_browser_track()` 则以 bulk/sc coverage、
feature、loop 和 gene 轨道组合呈现同一类区域。*

`plot_track` / `plot_browser_track` 的关键参数：

| 参数 | 作用 |
|---|---|
| `locus` / `region` | `"chr1:100000-200000"` 或 `(chrom, start, end)` |
| `groupby` / `group_by` | 聚合成 cluster 均值的分组列 |
| `plot_summary` | `bulkTrack`、`scTrack`、`featureTrack`、`loopTrack`、`geneTrack` |
| `tile_size` / `max_cells` / `min_cells` | fragments 分箱尺度与每组建库抽样 |
| `norm_method` | `ReadsInTSS`、`ReadsInPromoter`、`NFrags`、`nCells`、`none` |
| `features` / `loops` / `highlight` | 显式 interval、染色质环及高亮区域 |
| `loops="co_accessibility"` / `"peak2gene"` / `"both"` | 自动联动过滤后的 Co-accessibility 与 Peak2Gene loops |
| `gene_symbol` + `use_matrix` | 按 TSS 扩展区域并附加 GeneScore/GIM 分组分布 |

仓库内的 `testdata/pbmc3k_refdata.h5ad` 是 RNA-only 数据，因此真实数据只验证
`has_genome_track() == False`；ATAC 与基因结构行为由独立合成夹具验证。

## Motif 与调控分析

`pyguanaco.footprinting` 已改为原生 AnnData 接口，不依赖 ArchPy、Arrow
或 `ArchRProject`。输入 AnnData 的约定是：

- `adata.X` 或指定 `layers[...]`：细胞 × 峰的稀疏/稠密可及性矩阵；
- `adata.var`：包含 `chrom`（或 `seqnames`）、`start`、`end`；
- `adata.obs`：用于比较的分组元数据；
- `adata.obsm`：`X_pca`、`X_umap` 等降维坐标；
- `adata.uns["genome"]`：可保存 `fasta` 与 `gtf` 路径。

Motif 匹配、背景峰、motif 偏差和峰-基因关联都以 AnnData 标准字段持久化：

- `adata.varm["Motif_matches"]`：峰 × motif 稀疏二元匹配矩阵；
- `adata.uns["Motif_motif_names"]`、`Motif_motif_ids`、`Motif_motif_params`：motif 名称与参数；
- `adata.uns["background_peaks"]`：GC/深度匹配的背景峰索引；
- `adata.obsm["MotifMatrix_z"]`、`MotifMatrix_deviations`：每个细胞 × motif 的偏差结果；
- `adata.uns["peak2gene_links"]`：基于 GTF TSS 与表达矩阵计算的峰-基因关联。

完整示例：

```python
from pyguanaco import (
    SingleCellView,
    add_bgd_peaks,
    add_deviations_matrix,
    add_motif_annotations,
    add_peak2gene_links,
    attach_gene_annotation,
    attach_motif_positions,
    get_motif_deviations,
    load_gtf_genes,
    motif_group_enrichment,
    plot_track,
)

gtf = "../ArchPy/genome/gencode.v38.annotation.gtf"
fasta = "../ArchPy/genome/GRCh38.p13.genome.fa"

# 解析 GENCODE GTF，保存 0-based 坐标和 TSS
genes = load_gtf_genes(gtf, genes=["GATA1", "CEBPA", "EBF1", "IRF4"])
attach_gene_annotation(atac_adata, gtf, genes=genes, genome_fasta=fasta)

# 使用包内 cisbp / JASPAR / HOMER / ENCODE PWM 数据库扫描峰序列
add_motif_annotations(
    atac_adata,
    motif_set="cisbp",
    species="human",
    name="Motif",
    genome_fasta=fasta,
)

# 分组 marker 峰的 motif 富集
enrichment = motif_group_enrichment(
    atac_adata,
    groupby="Clusters",
    peak_annotation="Motif",
)

# chromVAR 风格单细胞 motif 偏差
add_bgd_peaks(atac_adata, genome_fasta=fasta, n_iterations=50)
add_deviations_matrix(atac_adata, peak_annotation="Motif")
z = get_motif_deviations(atac_adata, motifs=["GATA1", "CEBPA"], assay="z")

# 将 motif 位点接入现有基因组轨道图
attach_motif_positions(
    atac_adata,
    motifs=["GATA1", "CEBPA"],
    genome_fasta=fasta,
)
track = plot_track(SingleCellView(atac_adata), "chr19:33000000-33400000",
                   groupby="Clusters")
```

![8 个 cluster 的 motif activity 点图](docs/assets/atac-motif-dotplot.png)

*图 3：`plot_dot()` 展示 top variable motif 的 cluster 均值 z-score 与检测比例。
颜色表示标准化活性，点面积经过 `sqrt` 感知缩放。原始均值见
[`output/atac/de_plots/motif_cluster_means.csv`](output/atac/de_plots/motif_cluster_means.csv)。*

![ATAC 分析总览：UMAP cluster、CEBPA motif activity、motif 点图和统计小提琴图](docs/assets/atac-overview.png)

*图 4：`pipeline_atac.py` 生成的 ATAC 2×2 总览。左侧为 cluster 嵌入，右上为
motif activity，左下为 motif 点图，右下为带校正 p 值的组间小提琴图。*

峰-基因关联可以直接接收另一个 RNA AnnData：

```python
add_peak2gene_links(
    atac_adata,
    gene_adata=rna_adata,
    gtf_path=gtf,
    groupby="Clusters",
)
```

Co-accessibility 与 peak-to-gene linkage 默认遵循 ArchR 的 KNN metacell 流程：
先按 LSI 维度筛选和 row-wise scaling 构建低重叠 metacell，再对 group-sum
矩阵按 metacell 深度归一化到 `10000` 并做 `log2(x + 1)`。Peak2GeneLinkage
默认使用 `GeneIntegrationMatrix` 和 `X_lsi`，并保存 `VarQATAC` / `VarQRNA`
用于 ArchR 风格过滤。

```python
from pyguanaco import (
    add_co_accessibility,
    add_peak2gene_links,
    get_co_accessibility,
    get_peak2gene_links,
    plot_browser_track,
)

add_co_accessibility(
    atac_adata,
    reduced_dims="X_lsi",
    k=100,
    knn_iteration=500,
    overlap_cutoff=0.8,
    max_dist=100_000,
)
co_loops = get_co_accessibility(atac_adata, cor_cutoff=0.5)

add_peak2gene_links(
    atac_adata,
    use_matrix="GeneIntegrationMatrix",
    reduced_dims="X_lsi",
    max_dist=250_000,
)
p2g_loops = get_peak2gene_links(
    atac_adata,
    cor_cutoff=0.45,
    fdr_cutoff=1e-4,
    var_cutoff_atac=0.25,
    var_cutoff_rna=0.25,
)
```

`plot_browser_track()` 默认自动读取过滤后的 co-accessibility loops；也可以通过
`loops="peak2gene"` 或 `loops="both"` 绘制 peak-to-gene linkage，或同时显示
两类调控环。多组 loops 会分成独立子轨道，配色和全局数值范围与 ArchR
`plotBrowserTrack` 风格一致。

独立测试脚本 [`co2p2g_atac.py`](co2p2g_atac.py) 默认读取
`output/atac/pipeline/pipeline_atac.h5ad`，结果写入 `output/atac/co2p2g/`：

```bash
.venv/bin/python co2p2g_atac.py \
  --output-dir output/atac/co2p2g \
  --figure-format html \
  --force
```

脚本输出过滤后的 `co_accessibility.csv`、`peak2gene_links.csv`、更新 H5AD、
`co2p2g_manifest.json`，以及 co-accessibility、peak-to-gene 和联合 browser
track 图与 peak-to-gene heatmap。ArchR 风格 group heatmap 还会同步写出
`peak2gene_group_heatmap_matrices.npz` 与
`peak2gene_group_heatmap_gene_labels.csv`：

```python
from pyguanaco import plot_peak2gene_group_heatmap

fig = plot_peak2gene_group_heatmap(
    atac_adata,
    group_by="Clusters",
    k=25,
    label_genes=3,  # 每个 KMeans block 标出主要 gene
)

# 实际绘图矩阵、分组和 block→gene 映射已保存在 adata.uns
bundle = atac_adata.uns["peak2gene_group_heatmap"]
```

输出
[`peak2gene_group_heatmap_matrices.npz`](output/atac/co2p2g/peak2gene_group_heatmap_matrices.npz)
包含实际绘制的 `ATAC`、`RNA`、`kmeans_id`、`column_groups`、`group_names`
以及 block gene 注释；H5AD 的 `uns["peak2gene_group_heatmap"]` 保存同一组
内容，便于重新载入和二次绘图。

![Co-accessibility 与 peak-to-gene browser tracks](docs/assets/atac-co2p2g-combined.png)

*图：`plotBrowserTrack` 在同一基因位点联动显示 bulk coverage、peaks、
Co-accessibility loops、Peak2Gene loops 和 GTF 基因模型。Co-accessibility 与
Peak2GeneLinkage 分别在独立 loop 子轨道绘制，使用 ArchR 风格全局配色。*

真实数据运行汇总（5,159 cells × 67,315 peaks，30 维 `X_lsi`）：

| 指标 | 结果 |
|---|---:|
| LSI 特征数 | 25,000 |
| KNN metacells | 484 |
| Co-accessibility 总候选峰对 | 412,975 |
| Co-accessibility loops（`cor >= 0.5`） | 46,753 |
| Peak2Gene 总候选对 | 407,844 |
| Peak2Gene links（`cor >= 0.45`、`FDR <= 1e-4`、`VarQ > 0.25`） | 11,580 |
| 自动展示位点 | `chr12:110679949-110938880` |
| 最高分 P2G link | `HVCN1`（`cor ≈ 0.962`） |

数值结果见
[`co_accessibility.csv`](output/atac/co2p2g/co_accessibility.csv)、
[`peak2gene_links.csv`](output/atac/co2p2g/peak2gene_links.csv) 和
[`co2p2g_manifest.json`](output/atac/co2p2g/co2p2g_manifest.json)。

![Peak-to-gene linkage heatmap](docs/assets/atac-peak2gene-heatmap.png)

*图：过滤后的 peak-to-gene links 相关性热图；用于检查位点-基因连接的强度
分布和显著 link 汇总。*

![ArchR-aligned peak-to-gene group heatmap](output/atac/co2p2g/figures/peak2gene_group_heatmap.png)

*图：ArchR 对齐的 `plotPeak2GeneHeatmap`。ATAC 与 RNA 矩阵按 KMeans block
排序，顶部颜色条表示 metacell 的 cluster 分组；右侧 “Primary genes” 列按
block 展示 `label_genes` 个主要 gene（默认 3 个），用于直接读取 peak→gene
映射关系。*

| Group heatmap 产物 | 内容 |
|---|---|
| [`figures/peak2gene_group_heatmap.png`](output/atac/co2p2g/figures/peak2gene_group_heatmap.png) | 带主要 gene 标注的 ArchR 风格热图 |
| [`peak2gene_group_heatmap_matrices.npz`](output/atac/co2p2g/peak2gene_group_heatmap_matrices.npz) | 实际显示矩阵、分组、KMeans block 与 gene 注释数组 |
| [`peak2gene_group_heatmap_gene_labels.csv`](output/atac/co2p2g/peak2gene_group_heatmap_gene_labels.csv) | 每个 block 的主要 gene、link 数、最高 correlation、代表 peak 与 FDR |

### GeneScoreMatrix、MAGIC 与 peak→gene 注释

`pyguanaco.matrices` 完全基于 AnnData 构造和保存结果：

```python
from pyguanaco import (
    add_gene_score_matrix,
    add_impute_weights,
    annotate_peak_table,
    impute_gene_scores,
)

# 有 fragments 时按 ArchR GeneScore 模型构建；无 fragments 时回退 PeakMatrix
add_gene_score_matrix(
    atac_adata,
    use_matrix="PeakMatrix",
    max_dist=100_000,
    distance_decay=5_000,
    tile_size=500,
    gene_upstream=5_000,
    gene_types=("protein_coding", "lncRNA"),
    exclude_chr=("chrY", "chrM"),
    scale_to=10_000,
)

# 全局 MAGIC 转移矩阵保存在 obsp，插补结果不覆盖原始矩阵
add_impute_weights(atac_adata, reduced_dims="X_lsi", td=3)
impute_gene_scores(atac_adata, matrix_name="GeneScoreMatrix")

# 为 peak 差异结果增加 gene 列
peak_markers = annotate_peak_table(atac_adata, peak_markers)
```

默认 gene universe 会保留 `protein_coding + lncRNA`，排除 `chrY/chrM` 与
pseudogene、miRNA、rRNA 等注释，并按唯一 gene symbol 去重。对当前 GENCODE v38
注释，旧版会得到 60,649 个 gene records，新默认得到 36,658 个唯一 gene（其中
31 个重复 symbol 被合并）。

存在 fragments 时使用 ArchR 的 endpoint tile 模型：500 bp tile、
`ceiling=4`、5 kb upstream gene body 扩展、`exp(-|x|/5000)+exp(-1)` 距离权重、
gene-length scale 与每细胞 `scale_to=10,000` 归一化。PeakMatrix 回退只在
AnnData 没有 fragments 且没有 fragments_path 时使用。

主要字段为 `obsm["GeneScoreMatrix"]`（稀疏 cells × genes）、
`obsm["GeneScoreMatrix_imputed"]`、`obsp["MAGIC_weights"]` 以及对应的
`uns` 名称和参数。`annotate_peak_table` 优先使用与 peak 的 gene body/promoter
重叠的基因，其次使用 summit 附近的最近基因；多个基因按距离排序并以 `;`
连接，无注释时回退到 `adata.var["nearest_gene"]`。

`pyguanaco.de.get_marker_features` 可直接读取 `GeneScoreMatrix` 和
`GeneScoreMatrix_imputed`。常规统计检验建议默认使用未插补的
`GeneScoreMatrix`，插补矩阵用于敏感性分析或展示，避免扩散平滑导致显著性
膨胀。

固定宽度 tile matrix 也直接写入 AnnData，不需要 Arrow 文件：

```python
from pyguanaco import add_tile_matrix

add_tile_matrix(
    atac_adata,
    chrom_lengths=chrom_sizes,
    fragments_path="fragments.tsv.gz",
    tile_size=500,
)
```

### scATAC–scRNA 跨平台整合

整合完全在 Python/AnnData 内完成，不调用 Seurat、ArchR、ArchPy 或 Arrow：

```python
from pyguanaco import add_gene_integration_matrix

add_gene_integration_matrix(
    atac_adata,
    rna_adata,
    use_matrix="GeneScoreMatrix",
    group_rna="agg",
    n_genes=2_000,
    use_imputation=True,
    reduced_dims="X_lsi",
    name_group="predictedGroup",
)
```

RNA 使用 `layers["counts"]` 做 CP10k + `log1p`（不会误用已经缩放的 `X`），
在 RNA/ATAC 交集上选择高变基因，分别标准化 ATAC GeneScore 与 RNA 后执行
CCA。互近邻锚点经邻域一致性过滤后，按权重转移 RNA 细胞名、细胞类型与表达
谱。与 ArchR 相同，先在对数空间完成锚点加权，再用 `expm1` 还原并按每个
ATAC 细胞归一化到 `scale_to=10,000`，最终保存为 `NormCounts` 空间。
输出支持 `group_list` 约束匹配，并按交集基因顺序保存：

| 字段 | 内容 |
|---|---|
| `obsm["GeneIntegrationMatrix"]` | 稀疏 cells × genes，ArchR 对齐的 `NormCounts` 空间预测表达 |
| `uns["GeneIntegrationMatrix_names"]` | 与矩阵列对齐的、过滤后 GeneScoreMatrix 与 RNA `var_names` 的全部交集基因 |
| `uns["GeneIntegrationMatrix_params"]` | CCA、HVG、MAGIC、block、归一化空间与随机种子参数 |
| `obs["predictedCell"]` | 权重最高的 scRNA 参考细胞 |
| `obs["predictedGroup"]` / `obs["predictedScore"]` | 加权细胞类型与置信度 |

`n_genes` 只控制 CCA 使用的 variable genes，不会限制最终输出 gene 数；输出
gene universe 是过滤后 GeneScoreMatrix 与 RNA `var_names` 的完整交集。当前
PBMC RNA 参考只有 20,729 个 `var_names`，因此 GIM 的 16,287 个基因是这一
输入交集的结果；GIM 不会继承未经过滤的 60k GENCODE 注释。

预测表达可直接与 GeneScoreMatrix 在嵌入图上做 raw/imputed 对比：

```python
from pyguanaco import plot_embedding_comparison

comparison = plot_embedding_comparison(
    atac_adata,
    features=["CD3D", "MS4A1", "CD14", "NKG7"],
    matrices=("GeneScoreMatrix", "GeneIntegrationMatrix"),
    embedding="X_umap",
    impute_weights="MAGIC",
    compare_imputed=True,
)
```

### Positive TF-Regulator

`identify_positive_tf_regulators` 按 ArchR 流程组合 motif z-score 的
cluster 间差异和 `GeneScoreMatrix`：

1. 按 `group_by` 聚合 motif z-score，并计算
   `max_delta = max(mean) - min(mean)`；
2. 从 `reduced_dims` 构造非重叠 KNN metacell，在 metacell 均值上计算 gene
   score 与 motif 的相关系数及 Bonferroni `padj`；
3. 通过 `MotifMatrix_tf_names`（或 motif variant 后缀清理）将 `CEBPA_1`、
   `CEBPA_2` 等 variant 映射到 TF 基因；
4. 对每个 TF 保留绝对相关系数最大的 motif variant；
5. 以 `cor > 0.5`、`padj < 0.01` 和 `max_delta > 75% 分位数` 标记
   `TFRegulator == "YES"`。

```python
from pyguanaco import (
    get_positive_tf_regulators,
    identify_positive_tf_regulators,
    plot_tf_regulators,
)

tf_regulators = identify_positive_tf_regulators(
    atac_adata,
    group_by="Clusters",           # 仅用于 max_delta
    reduced_dims="X_lsi",          # 用于 KNN metacell 相关性
    gene_matrix="GeneScoreMatrix",
    motif_matrix="MotifMatrix",
    cor_threshold=0.5,
    padj_threshold=0.01,
)

positive = get_positive_tf_regulators(atac_adata, only_positive=True)
plot_tf_regulators(atac_adata, x="neg_log10_padj").show()
```

`get_group_se` 和 `correlate_matrices` 同样只接收 AnnData 对象。
`plot_tf_regulators` 支持 `cor` 或 `neg_log10_padj` 火山图式横轴；显著 TF 同时
使用不同 marker 形状和直接文字标注。默认 `label_column="motif"`，YES 点只显示
motif variant 名，例如 `CEBPA_1`，不再拼接 TF 或 gene 名；也可显式改为
`label_column="tf"`。标签会自动避让其他标签与数据点，全部保留而不静默丢弃。
当 `x="cor"` 时，相关性竖虚线固定在 `0.0`；x 轴范围也会包含该参考线。

![Positive TF-Regulator 散点图：相关性与 cluster 间 maxDelta](docs/assets/positive-tf-regulators.png)

*图 5：`plot_tf_regulators(x="cor")`。显著 TF 使用菱形和 `stallion` 红色，并直接
标出 motif 名称；灰色为 `NO`，竖向虚线对应相关性 `0.0`，横向虚线对应
`max_delta` 阈值。*

![Positive TF-Regulator 火山图：显著性、效应量与直接标签](docs/assets/positive-tf-regulators-volcano.png)

*图 6：`plot_tf_regulators(x="neg_log10_padj")`。当前真实数据中 CEBPA 与 SPI1
满足全部三项条件。*

当前真实数据的 Positive TF-Regulator 结果如下，完整文件见
[`positive_tf_regulators.csv`](output/atac/de_plots/positive_tf_regulators.csv)：

| TF | Motif | Gene | cor | Bonferroni padj | maxDelta | TFRegulator |
|---|---|---|---:|---:|---:|---|
| CEBPA | CEBPA_1 | CEBPA | 0.8401 | 9.41e-89 | 3.583 | **YES** |
| SPI1 | SPI1_2 | SPI1 | 0.6911 | 2.73e-47 | 3.199 | **YES** |
| PAX5 | PAX5_1 | PAX5 | 0.6068 | 1.59e-33 | 0.750 | NO |
| IRF4 | IRF4_2 | IRF4 | 0.3480 | 1.69e-09 | 1.062 | NO |
| STAT1 | STAT1_2 | STAT1 | -0.2441 | 1.79e-04 | 0.843 | NO |
| GATA1 | GATA1_1 | GATA1 | 0.2383 | 2.99e-04 | 0.866 | NO |
| NFKB1 | NFKB1_2 | NFKB1 | 0.2083 | 3.51e-03 | 0.794 | NO |
| EBF1 | EBF1_2 | EBF1 | 0.1868 | 1.68e-02 | 1.084 | NO |

`pipeline_atac.py`（兼容入口为 `plots_de_scatac.py`）会自动构建或复用
`GeneScoreMatrix`，运行 Positive TF-Regulator 分析，并输出 `positive_tf_regulators.csv`、
`figures/positive_tf_regulators.png` 和
`figures/positive_tf_regulators_volcano.png`。peak marker 热图中的标签使用
`peak (gene)` 格式，例如 `chr9:107487151-107490633 (KLF4)`；底层特征名和
差异分析表保持不变。

包内随附 `jaspar_core`、`cisbp_human_v1/v2`、`cisbp_mouse_v1/v2`、
`homer` 和 `encode` PWM 数据库。源码树中的 Cython 扫描/偏差扩展会自动用于
加速；扩展不可用时回退到纯 NumPy 实现，结果保持一致。pipeline 配置检查时
建议同时提供 `fasta` 与 `gtf`。

## 差异分析

[`pyguanaco.de`](src/pyguanaco/de.py) 提供 AnnData 原生的差异分析，
支持 RNA 表达矩阵、ATAC peak matrix、layer 以及 MotifMatrix：

```python
from pyguanaco.de import get_marker_features, get_marker_genes

markers = get_marker_features(
    adata,
    group_by="Clusters",
    use_matrix="X",       # 或 PeakMatrix、GeneScoreMatrix、layer、"MotifMatrix"
    test_method="wilcoxon",
    bias=None,            # 自动使用可用的 QC/深度协变量
    norm_by=None,         # 计数矩阵自动按文库大小归一化
)

cluster_markers = get_marker_genes(
    markers,
    group_name="C1",
    fdr_threshold=0.05,
    log2fc_threshold=0.5,
    top_n=20,
)

heatmap = marker_heatmap(
    markers,
    cut_off="FDR <= 0.05 & Log2FC >= 0.5",
    n_top=10,
)
```

结果包含 `Log2FC`、`Mean`、`MeanBGD`、`MeanDiff`、`Pval`、`FDR` 和 `AUC`。
`pyguanaco.clustering.markers` 保留原有峰值分析默认参数，并委托给同一实现。

![peak 差异 marker 热图，行标签包含 peak 坐标与对应基因名](docs/assets/atac-peak-heatmap.png)

*图 7：`marker_heatmap()` / `plot_marker_heatmap()` 的 peak marker 热图。行标签
采用 `peak (gene)` 格式，例如 `chr2:1509107-1510197 (AC141930.2;TPO)`，同时
保留原始 peak 特征名用于矩阵查询。`n_top=10` 会在每个 group 内优先选择通过
阈值的 marker，再按 FDR、Log2FC 排序并补齐到 10 个，按 group 顺序合并去重；
8 个 group 最多显示 80 行，列保持 group 顺序以形成清晰的块状 marker 结构。*

差异分析返回的 assay 字段：

| 字段 | 含义 |
|---|---|
| `Log2FC` | 前景组相对背景组的 log2 fold change 或差值 |
| `Mean` / `MeanBGD` | 前景组和匹配背景组均值 |
| `MeanDiff` | `Mean - MeanBGD` |
| `Pval` / `FDR` | 原始 p 值与多重检验校正结果 |
| `AUC` | 配对 Mann–Whitney 效应量；正负方向辅助 marker 筛选 |

ATAC peak 差异结果会附加 `gene` 列，前 4 行为：

| group | peak | gene | Log2FC | FDR |
|---:|---|---|---:|---:|
| 1 | `chr9:107487151-107490633` | KLF4 | 2.774 | 1.12e-13 |
| 1 | `chr16:31128576-31130613` | RP11-388M20.2;KAT8 | 6.326 | 6.75e-11 |
| 1 | `chr19:13838701-13843424` | MIR23AHG | 2.404 | 3.98e-10 |
| 1 | `chr2:47070947-47073905` | AC073283.7;STPG4;RP11-761B3.1 | 2.651 | 3.95e-09 |

完整表格见
[`output/atac/de_plots/peak_de_markers.csv`](output/atac/de_plots/peak_de_markers.csv)。

## 绘图与视觉风格

[`pyguanaco.plots`](src/pyguanaco/plots) 是统一绘图命名空间，所有正式绘图函数
返回 Plotly `Figure`。绘图风格沿用原 `plotting` 的视觉体系：

- 离散色板默认使用 `stallion`；
- 连续色板支持 `solarExtra`、`horizonExtra`、`sambaNight`、`greyMagma`、
  `beach`、`comet` 和 `blueYellow`；
- z-score 图继续使用发散的 `pyguanaco_zscore`；
- 统一应用白底、细坐标轴、关闭默认网格和统一字体的主题。

可用的新增数据驱动绘图包括：

```python
from pyguanaco import (
    marker_heatmap,
    plot_enrich_heatmap,
    plot_enrichment_scatter,
    plot_fragment_sizes,
    plot_groups,
    plot_motif_enrich_heatmap,
    plot_peak2gene_heatmap,
    plot_sequence_logo,
    plot_tss_enrichment,
)
```

![RNA marker 表达与检测比例点图](docs/assets/rna-dotplot.png)

*图 8：`plot_dot()` 的 RNA marker 点图。颜色按基因做 z-score，面积映射检测
比例并应用 `sqrt` 感知缩放。*

![CD3D 分组小提琴图与内联统计标注](docs/assets/rna-violin.png)

*图 9：`plot_violin(..., stats_mode="mode1", correction="holm")`，图内直接给出
Holm 校正后的两两比较。*

| 分析目的 | 推荐 API | 主要参数 | 输出 |
|---|---|---|---|
| 连续表达/活性嵌入图 | `plot_embedding` | `color`、`cmap`、`selection` | Plotly scatter |
| 多 marker / 插补对比嵌入图 | `plot_embedding_features` / `plot_embedding_comparison` | `features`、`matrix`、`impute_weights` | raw/imputed 或 GIM 对比面板 |
| 多基因 dot plot | `plot_dot` | `groupby`、`dot_scale`、`color_clip` | 颜色 + 面积编码 |
| group × feature 矩阵 | `plot_matrix` | `scale_by`、`cmap` | 热图 |
| 分组分布比较 | `plot_violin` | `stats_mode`、`correction`、`facet_by` | 小提琴 + 统计括号 |
| 通用分组图 | `plot_groups` | `feature`、`color_by`、`plot_as` | box/violin/散点 |
| 差异结果热图 | `marker_heatmap` | `cut_off`、`n_top`、`feature_labels` | 每组 top-N 分块 marker 热图 |
| AnnData 直接 marker 热图 | `plot_marker_heatmap` | `features`、`feature_labels` | 组均热图 |
| motif/peak 富集 | `plot_motif_enrich_heatmap` | `cut_off`、`label_rows` | motif log10 FDR 热图 |
| Positive TF | `plot_tf_regulators` | `x`、`label_positive` | 散点/火山图 |
| 基因组轨道 | `plot_track` / `plot_browser_track` | `locus`/`region`、`plot_summary`、`mode` | 静态峰热图或 bulk/sc/feature/loop/gene 多轨图 |
| scATAC–scRNA 整合 | `add_gene_integration_matrix` | `group_rna`、`group_list`、`n_genes` | GIM 伪表达谱与预测标签 |

`pyguanaco.plotting` 仍可导入，但只作为 `pyguanaco.plots` 的兼容重导出层，
不依赖 ArchPy、ArchRProject 或 Arrow。

### Motif footprinting 与 Tn5 bias 校正

Motif footprinting 直接从 `adata.uns["fragments_path"]` 读取 10x
`fragments.tsv.gz`，按细胞组统计 motif 两侧的 Tn5 插入，并用组特异的 6-mer
observed/expected 频率建模 Tn5 序列偏好。实现会优先复用 BGZF/Tabix 区域索引，
motif 窗口查询使用 htslib/`tabix -R` C 后端和多线程，bias 样本通过随机基因组
窗口抽取，genome k-mer 计数持久化缓存到 `$PYGUANACO_CACHE_DIR`（默认
`~/.cache/pyguanaco`）。无索引时自动回退当前流式扫描：

```python
from pyguanaco.footprinting import (
    add_footprints,
    get_footprints,
    plotFootprints,
)

add_footprints(
    atac_adata,
    motifs=["GATA1", "CEBPA", "SPI1"],
    group_by="Clusters",
    flank=250,
    bin_size=1,
    normalization="Subtract",
    flank_norm=50,
    use_index=True,
    threads=4,
)

footprints = get_footprints(atac_adata, motifs=["GATA1", "CEBPA"])
figure = plotFootprints(
    atac_adata,
    motifs=["GATA1", "CEBPA"],
    norm_method="Subtract",
)
```

`normalize_footprints()` 支持 `None`、`Subtract` 和 `Divide`，并可选择边缘平滑
与外翼区（flank）归一化。结果保存在 `uns["Footprints_raw"]`、
`Footprints_bias`、`Footprints_normalized`、`Footprints_groups`、
`Footprints_motifs`、`Footprints_x` 和 `Footprints_tn5_oe` 中，可直接写入 H5AD。

![CEBPA、SPI1、IRF4、GATA1 和 PAX5 motif footprint 的 Tn5 bias 校正结果](docs/assets/atac-motif-footprints.png)

*图 10：`plotFootprints()` 展示多个 motif 在 8 个 cluster 中的 Tn5 插入分布。
`raw`、6-mer 背景模型 `bias` 与 `normalized` 结果同时保存在 H5AD 中；当前数值表
见 [`output/atac/motif_footprints.csv`](output/atac/motif_footprints.csv)。*

| footprint 字段 | 含义 |
|---|---|
| `raw` | 原始 motif 中心附近 Tn5 插入数 |
| `bias` | 组特异 6-mer observed/expected Tn5 偏好预测 |
| `normalized` | `Subtract` 或 `Divide` 校正后的 footprint |
| `groups` / `motifs` / `x` | cluster、motif 名称和相对 motif 的距离网格 |

## 10x ATAC 数据转换

[`process_10x_atac.py`](process_10x_atac.py) 直接读取 Cell Ranger ATAC 的
`outs/` 目录，不依赖 ArchPy 或 scanpy，并生成 pyGuanaco 原生 H5AD：

```bash
.venv/bin/python process_10x_atac.py \
  --input /home/ye/Data/UVR-17-Q-ATAC/outs \
  --output testdata/atac/UVR-17-Q-ATAC.h5ad \
  --gtf ../ArchPy/genome/gencode.v38.annotation.gtf \
  --genome-fasta ../ArchPy/genome/GRCh38.p13.genome.fa
```

也可以直接使用默认路径运行：

```bash
.venv/bin/python process_10x_atac.py
```

转换逻辑已经整合到 `pyguanaco.io.tenx_atac`，根目录脚本仅保留兼容 CLI。
Python API 为：

```python
from pyguanaco.io import process_10x_atac, read_10x_atac, validate_atac_adata

adata = read_10x_atac("/home/ye/Data/UVR-17-Q-ATAC/outs")
validate_atac_adata(adata)
process_10x_atac(
    "/home/ye/Data/UVR-17-Q-ATAC/outs",
    "testdata/atac/UVR-17-Q-ATAC.h5ad",
)
```

转换结果包含：

- `X`：细胞 × 峰的 Cell Ranger peak counts（稀疏 int32）；
- `var`：`chrom/start/end/width`、最近基因、距离、peak type、LSA dispersion；
- `obs`：`singlecell.csv` 的 QC、样本名、衍生指标和全部聚类；
- `obsm`：`X_lsi`、`X_tsne`、`X_cellranger_motifs`；
- `varm`：`LSA_components`；
- `uns`：`genome`（FASTA/GTF）、`gene_annotation`、Cell Ranger motif 名称、
  Cell Ranger 摘要和来源信息。

### ArchR 对齐的 ATAC QC

`process_10x_atac.py` 增加显式 `--run-qc` 流程；不传该参数时保持原有转换行为。
启用后会计算逐细胞 QC、写出指标/汇总表和三类图，并保存过滤后的 H5AD：

```bash
.venv/bin/python process_10x_atac.py \
  --run-qc \
  --qc-dir output/atac/qc \
  --qc-figure-format png \
  --qc-min-tss 4 \
  --qc-min-frags 1000 \
  --qc-max-frags 100000 \
  --qc-threads 4
```

Python API 可独立组合计算、标注、过滤和绘图：

```python
from pyguanaco import (
    add_atac_qc_metrics,
    filter_atac_qc,
    flag_atac_qc,
    plot_atac_qc_distributions,
    plot_atac_qc_scatter,
    plot_atac_qc_summary,
    summarize_atac_qc,
)

add_atac_qc_metrics(atac_adata)  # 单次扫描 fragments
flag_atac_qc(
    atac_adata,
    min_tss=4,
    min_frags=1_000,
    max_frags=100_000,
)
qc_summary = summarize_atac_qc(atac_adata, group_by="sample")
qc_filtered = filter_atac_qc(
    atac_adata,
    min_tss=4,
    min_frags=1_000,
    max_frags=100_000,
)

scatter = plot_atac_qc_scatter(atac_adata)          # log10(nFrags) vs TSS
distributions = plot_atac_qc_distributions(atac_adata)
pass_summary = plot_atac_qc_summary(atac_adata, group_by="sample")
```

| QC 指标 | ArchR 语义 | 默认过滤 |
|---|---|---:|
| `nFrags` | fragment 条数；忽略 fragments 第 5 列 `count` | `>= 1000` 且 `<= 100000` |
| `TSSEnrichment` | TSS `±50 bp` 中心窗相对 `±1900–2000 bp` 两侧背景的 enrichment，`minNorm=0.2` | `>= 4` |
| `NucleosomeRatio` | `(nDiFrags + nMultiFrags) / nMonoFrags`；147 bp 为单核小体阈值 | 可选最大值 |
| `PromoterRatio` | promoter 区 fragment endpoints / `2 × nFrags`，默认上游 2000 bp、下游 100 bp | 仅可视化 |
| `BlacklistRatio` | blacklist BED 中 endpoints / `2 × nFrags`；无 BED 时使用 Cell Ranger blacklist fragment 比例回退 | 可选最大值 |
| `nPeaks` / `nCounts` | peak 矩阵中每细胞非零 peak 数与总 counts | 可选最小 peak 数 |

`filter_atac_qc()` 返回新的 AnnData，原对象仍保留全部细胞及 `PassQC/QCReason`。
阈值、参数、来源和过滤计数保存在 `adata.uns["ATAC_QC"]`。存在 `.tbi` 索引时，
POSIX 环境默认按染色体并行扫描；整体耗时约为顺序版本的 1/3。

生成后可直接用于：

```python
import anndata as ad
from pyguanaco import SingleCellView, plot_embedding, plot_track

adata = ad.read_h5ad("testdata/atac/UVR-17-Q-ATAC.h5ad")
view = SingleCellView(adata, embedding_key="X_tsne")

plot_embedding(view, "Clusters")
plot_track(view, "chr19:33290000-33310000", groupby="Clusters")
```

`add_motif_annotations()`、`add_bgd_peaks()` 和 `add_deviations_matrix()` 会自动
从 `adata.uns["genome"]["fasta"]` 找到参考基因组。

### Peak2GO 代谢通路富集

`pyguanaco.enrich` 将 peak set 经 gene 调控层映射到代谢 GO/通路。所有计算均在
Python 中完成，不依赖 ArchPy、ArchR 或 R 包。实现和公式详见
[`peak2go.md`](peak2go.md)。

```python
from pyguanaco import (
    get_peak2go_results,
    load_msigmetabolismdb,
    plot_peak2go_enrichment,
    plot_peak2go_pathway_activity,
    run_peak2go_enrichment,
)

database = load_msigmetabolismdb(species="auto", adata=atac_adata)
result = run_peak2go_enrichment(
    atac_adata,
    group_by="Clusters",
    groups=["T cells"],
    method="BAG-Peak2GO",     # 默认；也支持 "module" / "tf"
    categories=("BP", "KEGG", "REACTOME"),
    n_top_peaks=2000,
    fragment_threads=4,
)
stored = get_peak2go_results(atac_adata)
plot_peak2go_enrichment(result, n=20)
plot_peak2go_pathway_activity(atac_adata, group_by="Clusters")
```

本次新增 API 与脚本：

| API / 脚本 | 用途 | 主要结果 |
|---|---|---|
| `GeneSetCollection` | 带物种、类别、term/成员索引的只读 gene-set 容器 | `terms`、`members`、`genes` |
| `gene_sets_from_mapping` | 将内存中的 `{term: [genes]}` 转成标准集合 | `GeneSetCollection` |
| `load_msigmetabolismdb` | 读取内置压缩数据库、原始 GMT 或自定义数据库目录 | `GeneSetCollection` |
| `run_peak2go_enrichment` | BAG / Module / TF-mediated 三路线统一入口 | enrichment、gene score、module、pathway activity |
| `get_peak2go_results` | 从 `adata.uns["Peak2GO"]` 和 `obsm` 重建结果 | 结果字典 |
| `plot_peak2go_enrichment` | 绘制单 program 效应图或 term × program dotplot | Plotly `Figure` |
| `plot_peak2go_pathway_activity` | 绘制单细胞/分组 pathway activity 热图 | Plotly `Figure` |
| `peak_enrich_go.py` | 从 marker peak 到三路线比较的完整真实数据测试脚本 | 表、图、H5AD、manifest |

`peaks` 可直接传入 peak 名 list、整数索引、Boolean mask、`{peak: score}`，或
`{group: {peak: score}}` 多组输入；未提供 score 时使用该 peak 的平均归一化
可及性。也可以传入 `gene_sets={...}` 使用自定义通路集合。

三种路线共享同一个 API：

- `BAG-Peak2GO`：fragment 局部侧翼/短 fragment 背景 + PeakMatrix +
  degree-normalized peak→gene 图 + RA-GSEA；
- `Module-Peak2GO`：共调控 peak module → gene → GO；
- `TF-mediated`：复用现有 `add_motif_annotations()`、
  `get_positive_tf_regulators()` 做 motif/TF 支持的候选调控证据。

内置数据库预处理资产位于 `src/pyguanaco/enrich/data/`，由
`scripts/preprocess_msigmetabolismdb.py` 从 `msigmetabolismdb/` 生成。
结果保存在 `adata.uns["Peak2GO"]` 和
`adata.obsm["Peak2GOPathwayActivity"]`，pathway 名称保存在
`adata.uns["Peak2GOPathway_names"]`。

批量 marker-peak 测试脚本：

```bash
.venv/bin/python peak_enrich_go.py \
  --input output/atac/co2p2g/co2p2g_atac.h5ad \
  --output-dir output/atac/enrich \
  --groupby Clusters \
  --n-peaks 100 \
  --figure-format png
```

脚本对每个 group 选择 top 100 peak markers，运行三种方法并生成比较表、
marker/富集/pathway activity 图、最终 H5AD 与 manifest，详见
[`peak2go.md`](peak2go.md)。

#### 真实数据验证结果

以下结果由 `peak_enrich_go.py` 在仓库真实 ATAC 数据上生成：

| 指标 | 结果 |
|---|---:|
| 输入矩阵 | 5,159 cells × 67,315 peaks |
| 分组与选峰 | 8 个 `Clusters` × 每组 top 100 = 800 peaks |
| 数据库 | human：5,402 terms、18,067 genes，16,571 genes 进入 peak→gene 网络 |
| 检验 term 数 | 5,207 |
| `BAG-Peak2GO` | 41,656 行，最小 FDR = 0.1514，0 个 FDR ≤ 0.05 |
| `Module-Peak2GO` | 114,554 行，最小 FDR = 0.0908，0 个 FDR ≤ 0.05 |
| `TF-mediated` | 41,656 行，最小 FDR = 0.1072，0 个 FDR ≤ 0.05 |
| BAG vs TF | top-20 term Jaccard 0.25–0.90（中位数 0.54）；NES Spearman 0.79–0.94 |
| BAG vs Module | top-20 term Jaccard 0.00–0.18（中位数 0.04）；NES Spearman -0.02–0.61 |
| 全流程运行时间 | 425.9 秒 |

这轮测试用于验证接口与流程可运行：每组仅选 100 个 peak，bootstrap 次数为
100，因此没有达到 `FDR ≤ 0.05` 的 term；该结果不应直接解释为生物学上的
阴性结论。BAG 与 TF 路线高度一致，Module 路线因先聚类再按 module 检验，
top-term 组成更分化。

![8 个 cluster 的 top-20 marker peak](docs/assets/atac-peak2go-markers-top20.png)

*图：每个 cluster 独立排序后的 top-20 marker peak。完整 800 个 peak 见
[`peak_markers_top100.csv`](output/atac/enrich/peak_markers_top100.csv)。*

![BAG-Peak2GO 三路线比较 dotplot](docs/assets/atac-peak2go-bag-dotplot.png)

![Module-Peak2GO dotplot](docs/assets/atac-peak2go-module-dotplot.png)

![TF-mediated Peak2GO dotplot](docs/assets/atac-peak2go-tf-dotplot.png)

*图：三种路线各自 top-20 term 的 NES 与 FDR。点大小表示 overlap，颜色表示
NES；多 program 标签自动旋转并保留为 dotplot，避免直接叠加文本造成重叠。*

![Peak2GO 三方法的一致性比较](docs/assets/atac-peak2go-method-comparison.png)

*图：每个 cluster 的最佳 term 显著性、top-20 term Jaccard、全部 tested term
的 NES Spearman 一致性。数值明细见
[`method_comparison.csv`](output/atac/enrich/method_comparison.csv)。*

完整结果文件：

| 产物 | 内容 |
|---|---|
| [`peak_markers_summary.csv`](output/atac/enrich/peak_markers_summary.csv) | 每个 group 的选峰数量、显著性数量与 log2FC 摘要 |
| [`enrichment_bag.csv`](output/atac/enrich/enrichment_bag.csv) | BAG-Peak2GO 全部 term × group 结果 |
| [`enrichment_module.csv`](output/atac/enrich/enrichment_module.csv) | Module-Peak2GO 全部 term × module 结果 |
| [`enrichment_tf.csv`](output/atac/enrich/enrichment_tf.csv) | TF-mediated 全部结果 |
| [`top_terms_comparison.csv`](output/atac/enrich/top_terms_comparison.csv) | 三路线并排 top terms |
| [`peak_enrich_go_manifest.json`](output/atac/enrich/peak_enrich_go_manifest.json) | 参数、数据库、耗时和输出清单 |

## scATAC 降维、聚类与轨迹

`pyguanaco.reduction`、`pyguanaco.clustering` 和
`pyguanaco.trajectory` 全部以 AnnData 为输入和输出，不再使用 `ArchRProject`
或 Arrow 文件。`add_iterative_lsi()` 在纯 Python 中复刻 ArchR `addIterativeLSI`
的核心流程：TF-IDF method 2、25,000 个特征、2 次迭代、离群细胞过滤与投影、
深度相关维度过滤、row-wise `scaleDims` 和纯 Python SNN/Louvain 迭代聚类。
`add_umap()` 默认参数与 ArchR `addUMAP` 对齐（40 邻域、`min_dist=0.4`、
cosine 距离）。这些接口独立于 scRNA 路径：

```python
from pyguanaco.clustering import add_clusters, get_marker_features, get_marker_genes
from pyguanaco.reduction import (
    add_harmony,
    add_iterative_lsi,
    add_tsne,
    add_umap,
)
from pyguanaco.trajectory import add_trajectory, get_trajectory, plot_trajectory

add_iterative_lsi(
    adata,
    use_matrix="PeakMatrix",
    name="IterativeLSI",
    iterations=2,
    var_features=25_000,
)
add_umap(adata, reduced_dims="IterativeLSI", name="UMAP")
add_clusters(adata, reduced_dims="IterativeLSI", name="Clusters")

markers = get_marker_features(
    adata,
    group_by="Clusters",
    use_matrix="PeakMatrix",
)
cluster_1_markers = get_marker_genes(markers, "C1", top_n=20)

add_trajectory(
    adata,
    trajectory=["C1", "C2", "C3"],
    group_by="Clusters",
    embedding="X_umap",
)
trajectory = get_trajectory(
    adata,
    use_matrix="PeakMatrix",
    features=cluster_1_markers["name"].tolist(),
)
```

`add_iterative_lsi()` 将结果写入 `obsm[name]`；`add_umap()` / `add_tsne()` 默认写入
`X_umap` / `X_tsne`；`add_clusters()` 写入分类类型的 `obs[name]`。Harmony 需要
`harmonypy`；Leiden 社区发现需要 `igraph` 与 `leidenalg`，缺失时使用确定性的
谱聚类回退。运行这些模块不会修改已有的 RNA 绘图、统计或 `SingleCellView` 行为。

![CEBPA motif 沿 PipelineTrajectory 的单细胞 pseudotime 轨迹](docs/assets/atac-trajectory-embedding.png)

*图 11：`plot_trajectory()` 在 `X_umap` 上绘制轨迹曲线，并按
`MotifMatrix:CEBPA_1` 着色；右侧显示 motif 随 pseudotime 的平滑趋势。*

![轨迹相关 motif 的 pseudotime 热图](docs/assets/atac-trajectory-heatmap.png)

*图 12：`plot_trajectory_heatmap()` 对 motif 轨迹做 pseudotime 分箱，并按变化幅度
排序。数值矩阵见
[`output/atac/trajectory_heatmap.csv`](output/atac/trajectory_heatmap.csv)。*

| 轨迹结果 | 保存位置 |
|---|---|
| pseudotime | `obs["<name>"]`、`output/atac/trajectory_pseudotime.csv` |
| 轨迹与 cluster 标签 | `TrajectoryMatrix.label`、轨迹热图第 1–2 列 |
| 平滑曲线 | `uns["<name>_trajectories"]` |
| motif/peak 轨迹 | `get_trajectory(...).data` |

## 完整 ATAC 流水线

[`pipeline_atac.py`](pipeline_atac.py) 现在是统一的 scATAC 分析入口，在转换后的
10x ATAC H5AD 上执行完整分析：

- scATAC–scRNA CCA 融合与 `GeneIntegrationMatrix` 伪表达谱
- MAGIC `ImputeWeights`，以及 `GeneScoreMatrix`/`GeneIntegrationMatrix`
  的 raw/imputed UMAP 对比
- PeakMatrix、GeneScoreMatrix、MotifMatrix 差异分析与 Positive TF-Regulator
- ArchR 风格 `plotBrowserTrack`：bulk、feature、loop、gene 多轨布局
- IterativeLSI、UMAP 与图聚类
- 每个 pipeline cluster 的 peak marker 检测与 marker dot plot
- 监督轨迹、motif 轨迹热图和单细胞 pseudotime
- 聚类与 QC 汇总
- CIS-BP/JASPAR/HOMER/ENCODE motif 扫描
- GC/可及性匹配的背景峰
- chromVAR 风格单细胞 motif deviation
- 每个 cluster 的 marker peak motif 超几何富集
- Motif footprinting、Tn5 6-mer bias 建模与 `Subtract`/`Divide` 校正
- 聚类/QC/motif 活性图、motif 点图、矩阵图、小提琴图及差异 marker 热图
- CEBPA 或其他基因位点的静态轨道图和 browser track
- `report.html`、处理后的 `pipeline_atac.h5ad` 和统一 manifest

`process_10x_atac.py` 导入的 `X_lsi` 是 Cell Ranger ATAC LSA 结果。
`pipeline_atac.py` 会在 `X_lsi` 或 `X_umap` 缺失时使用 ArchR 对齐的 pyGuanaco
实现重新计算；传入 `--force` 时会强制重算并覆盖已有 `X_lsi` 和 `X_umap`。
聚类、marker 展示、trajectory 和轨迹热图统一使用 `X_lsi` / `X_umap`。
旧版 `PipelineLSI` 与 `X_pipeline_umap` 已移除，读取旧 H5AD 时会自动清理这些
废弃字段。

默认输入为 `testdata/atac/UVR-17-Q-ATAC.h5ad`，scRNA 默认读取
`testdata/pbmc3k_refdata.h5ad`，默认输出到 `output/atac/pipeline/`：

```bash
.venv/bin/python pipeline_atac.py
```

常用参数：

```bash
.venv/bin/python pipeline_atac.py \
  --input testdata/atac/UVR-17-Q-ATAC.h5ad \
  --rna-input testdata/pbmc3k_refdata.h5ad \
  --rna-groupby agg \
  --output-dir output/atac/pipeline \
  --groupby Clusters \
  --embedding-key X_umap \
  --force \
  --motif-set cisbp \
  --motif-panel all \
  --n-background 20 \
  --top-n-motifs 8 \
  --top-n-markers 10 \
  --integration-n-genes 2000 \
  --integration-markers CD3D MS4A1 CD14 NKG7 \
  --gene CEBPA \
  --footprint-flank 250 \
  --footprint-bin-size 1 \
  --footprint-kmer-length 6 \
  --footprint-min-cells 25 \
  --footprint-normalization Subtract \
  --figure-format png
```

motif 扫描与展示范围分开控制：

- 默认 `--motif-panel all`，把所选数据库的全部 motif PWM 交给
  `add_motif_annotations()`；human CIS-BP 在 `--width 7` 下包含 1,759 个 motif
  variants、867 个 TF；
- 显式 `--motifs` 会覆盖 `--motif-panel`，只扫描指定 TF/motif；
- `--motif-panel curated` 才启用旧的 8-TF PBMC panel；
- `--top-n-motifs` 只限制 embedding、dotplot、matrix summary、trajectory 和
  footprint 等摘要图，不会截断 `Motif_matches`、`MotifMatrix` 或 motif DE；
- 当 motif 来源、panel、宽度、cutoff 或自定义文件发生变化时，pipeline 会
  自动识别旧注释失效并重新扫描；`--force-motifs` 仍可强制重建。

如果 H5AD 没有 `uns["fragments_path"]`，或者需要暂时跳过片段扫描，可以传入
`--skip-footprints`；不提供 RNA 时可加 `--skip-integration`。无头环境无法使用
Kaleido 静态导出时，可传 `--figure-format html` 保存交互式 Plotly 图。

输出结构：

```text
output/atac/pipeline/
├── figures/
│   ├── embedding_clusters.png
│   ├── embedding_qc.png
│   ├── embedding_motif.png
│   ├── embedding_imputation_CD3D.png
│   ├── motif_dotplot.png
│   ├── motif_matrix.png
│   ├── motif_violin.png
│   ├── track_locus.png
│   ├── browser_track.png
│   ├── overview_combined.png
│   ├── pipeline_reduction_clusters.png
│   ├── peak_marker_dotplot.png
│   ├── peak_marker_heatmap.png
│   ├── genescore_marker_heatmap.png
│   ├── motif_marker_heatmap.png
│   ├── positive_tf_regulators.png
│   ├── trajectory_embedding.png
│   ├── trajectory_heatmap.png
│   └── motif_footprints.png
├── pipeline_atac.h5ad
├── report.html
├── pipeline_manifest.json
├── peak_de_markers.csv
├── genescore_de_markers.csv
├── motif_de_markers.csv
├── positive_tf_regulators.csv
├── cluster_summary.csv
├── cluster_qc_summary.csv
├── top_variable_motifs.csv
├── motif_deviation_z.csv
├── motif_cluster_means.csv
├── motif_cluster_enrichment.csv
├── top_motif_pairwise_statistics.csv
├── top_motif_statistics.json
├── peak_type_summary.csv
├── lsi_variance.csv
├── pipeline_lsi_variance.csv
├── pipeline_cluster_summary.csv
├── peak_markers.csv
├── trajectory_pseudotime.csv
├── trajectory_heatmap.csv
└── motif_footprints.csv
```

## scATAC 差异分析与 Positive TF-Regulator

差异分析、Positive TF-Regulator 与相关绘图已经合并进
[`pipeline_atac.py`](pipeline_atac.py)。[`plots_de_scatac.py`](plots_de_scatac.py)
保留为兼容入口，只把历史参数转调给统一流水线，不再维护第二套实现：

```bash
.venv/bin/python pipeline_atac.py \
  --input testdata/atac/UVR-17-Q-ATAC.h5ad \
  --rna-input testdata/pbmc3k_refdata.h5ad \
  --output-dir output/atac/pipeline \
  --groupby Clusters \
  --embedding-key X_umap
```

统一流程会：

1. 计算 PeakMatrix、GeneScoreMatrix 和 MotifMatrix 分组差异；
2. 为 peak 差异表增加 `gene` 列，并以 `peak (gene)` 作为热图行标签；
3. 构建或复用 `GeneScoreMatrix`，并为三个矩阵分别生成 DE marker 热图和矩阵均值热图；
4. 使用 `Clusters` 计算 `max_delta`，使用 `X_lsi` 的非重叠 KNN metacell 计算
   TF–motif 相关性；
5. 以 Bonferroni `padj`、`cor` 和 `max_delta` 分位数筛选 Positive TF；
6. 输出图表、汇总表、manifest 和更新后的 H5AD（可指定 `--h5ad-output`）。

此前独立脚本生成的历史结果仍保留在 `output/atac/de_plots/`；新运行默认写入
`output/atac/pipeline/`。

仓库中保留的历史 curated-panel 真实数据结果（8 个 TF、28 个 motif variants）。
其中 GeneScoreMatrix 的 60,649 列来自旧版未过滤 GENCODE 注释；当前代码默认会
过滤为约 36,658 个 `protein_coding + lncRNA` 唯一 gene symbol：

| 矩阵 | 检验 feature 数 | marker 行数（最多 8×10） | 唯一 marker 数 |
|---|---:|---:|---:|
| PeakMatrix | 67,315 | 71 | 68 |
| GeneScoreMatrix | 60,649（旧版未过滤） | 70 | 62 |
| MotifMatrix | 28 | 32 | 19 |

marker 表会为每个 group 独立排序并补足到 `top_n_markers`：优先收录通过阈值的
marker，再按 FDR 和 Log2FC 补齐；同一个 marker 同时属于多个 cluster 时只保留
首次出现，因此最多有 `n_groups × top_n_markers` 行，但可能因跨组重复而更少。

| 输出 | 说明 |
|---|---|
| [`peak_de_markers.csv`](output/atac/de_plots/peak_de_markers.csv) | peak DE 结果，含 `gene` 注释 |
| [`genescore_de_markers.csv`](output/atac/de_plots/genescore_de_markers.csv) | GeneScoreMatrix DE marker |
| [`genescore_de_summary.csv`](output/atac/de_plots/genescore_de_summary.csv) | 每个 cluster 的 GeneScore 显著数量 |
| [`motif_de_markers.csv`](output/atac/de_plots/motif_de_markers.csv) | motif variant DE markers |
| [`motif_de_summary.csv`](output/atac/de_plots/motif_de_summary.csv) | 每个 cluster 的 motif 显著数量 |
| [`motif_de_significance.csv`](output/atac/de_plots/motif_de_significance.csv) | motif × cluster `-log10(FDR)` |
| [`positive_tf_regulators.csv`](output/atac/de_plots/positive_tf_regulators.csv) | 每个 TF 的最佳 motif variant 与 YES/NO 判定 |
| [`figures/peak_marker_heatmap.png`](output/atac/de_plots/figures/peak_marker_heatmap.png) | peak marker 热图，行标签附 gene |
| [`figures/peak_marker_matrix_heatmap.png`](output/atac/de_plots/figures/peak_marker_matrix_heatmap.png) | peak 矩阵均值热图 |
| [`figures/genescore_marker_heatmap.png`](output/atac/de_plots/figures/genescore_marker_heatmap.png) | GeneScore DE marker 热图 |
| [`figures/genescore_marker_matrix_heatmap.png`](output/atac/de_plots/figures/genescore_marker_matrix_heatmap.png) | GeneScore 矩阵均值热图 |
| [`figures/motif_marker_heatmap.png`](output/atac/de_plots/figures/motif_marker_heatmap.png) | motif DE marker 热图 |
| [`figures/motif_marker_matrix_heatmap.png`](output/atac/de_plots/figures/motif_marker_matrix_heatmap.png) | Motif 矩阵均值热图 |
| [`figures/positive_tf_regulators.png`](output/atac/de_plots/figures/positive_tf_regulators.png) | 相关性 × maxDelta 散点图 |
| [`figures/positive_tf_regulators_volcano.png`](output/atac/de_plots/figures/positive_tf_regulators_volcano.png) | `-log10(FDR)` × maxDelta 火山图 |
| [`plots_de_scatac_manifest.json`](output/atac/de_plots/plots_de_scatac_manifest.json) | 参数、数据规模、输出文件和运行状态 |

![GeneScoreMatrix 差异 marker 热图](docs/assets/genescore-marker-heatmap.png)

*图 13：GeneScoreMatrix DE marker 热图。8 个 cluster 按组顺序排列，每组最多
10 个 marker；当前结果显示 62 个唯一基因。*

![GeneScoreMatrix 直接矩阵均值热图](docs/assets/genescore-marker-matrix-heatmap.png)

*图 14：直接从 `obsm["GeneScoreMatrix"]` 计算的 cluster 均值 z-score 热图。*

![MotifMatrix 差异 marker 热图](docs/assets/motif-marker-heatmap.png)

*图 15：旧版 curated 8-TF panel 的 MotifMatrix DE marker 热图。当前代码默认扫描
完整 CIS-BP 数据库，重新运行后会得到更完整的 motif matrix 和按 cluster 分块的
top-N marker 热图。*

![MotifMatrix 直接矩阵均值热图](docs/assets/motif-marker-matrix-heatmap.png)

*图 16：直接从 `obsm["MotifMatrix_z"]` 计算的 cluster 均值热图。*

当前测试数据的 Positive TF-Regulator 结果中，CEBPA 与 SPI1 为 `YES`；完整数值
见前文示例表及 [`positive_tf_regulators.csv`](output/atac/de_plots/positive_tf_regulators.csv)。

## 测试数据工具

原始 PBMC 数据为 16,861 × 20,729。先验证契约：

```bash
.venv/bin/python scripts/prepare_testdata.py \
  --input testdata/pbmc3k_refdata.h5ad \
  --validate-only
```

需要快速集成测试子集时，可输出确定性的小型 H5AD：

```bash
.venv/bin/python scripts/prepare_testdata.py \
  --input testdata/pbmc3k_refdata.h5ad \
  --output /tmp/pbmc3k_prepared.h5ad \
  --n-cells 600 \
  --n-genes 1500 \
  --seed 0
```

脚本在 backed 模式下按元数据分层抽样细胞，并保留 marker 基因和
highly-variable genes，不会加载完整表达矩阵。

## 完整 RNA 流水线

仓库根目录的 [`pipeline_rna.py`](pipeline_rna.py) 会把当前项目的主要能力串成
一次可复现运行：数据校验、marker 分组统计、Kruskal–Wallis、Holm 校正两两比较、
OLS 协变量模型、CD3D 高表达细胞选择、点图、矩阵图、嵌入图、带内联统计的小提琴图、
2×2 拼图、HTML 报告和审计 manifest。

直接使用仓库测试数据运行：

```bash
.venv/bin/python pipeline_rna.py
```

默认输入为 `testdata/pbmc3k_refdata.h5ad`，默认输出目录为 `output/rna/`：

```text
output/rna/
├── figures/
│   ├── dotplot_markers.png
│   ├── matrix_markers.png
│   ├── embedding_cd3d_selection.png
│   ├── embedding_agg.png
│   ├── violin_cd3d_by_agg.png
│   └── overview_combined.png
├── report.png
├── pipeline_manifest.json
├── group_summary.csv
├── marker_group_statistics.csv
├── selected_cells.csv
├── cd3d_pairwise_statistics.csv
└── cd3d_statistics.json
```

可通过参数替换输入、分组、嵌入或 marker：

```bash
.venv/bin/python pipeline_rna.py \
  --input testdata/pbmc3k_refdata.h5ad \
  --output-dir output/rna \
  --groupby agg \
  --embedding-key X_umap \
  --top-n-selection 200 \
  --markers CD3D IL7R NKG7 MS4A1 CD14 LYZ
```

默认脚本输出可直接分享的 PNG 静态图；需要交互浏览时可调用
`save(fig, "figure.html", format="html")` 导出内嵌 Plotly 运行时的离线 HTML。
`pipeline_manifest.json` 记录输入、参数、数据规模、统计摘要、输出文件和包版本。

## 导出

```python
from pyguanaco import build_report, export_stats, save, stack

combined = stack([dot, embedding], ncols=2)
save(combined, "combined.html", format="html")
build_report({"dot": dot, "embedding": embedding}, stat_results=[result])
export_stats([result], "stats.json")
```

SVG/PNG/PDF 导出需要安装 `pyguanaco[export]`（Kaleido）；HTML 与审计 JSON
不依赖 Kaleido。

| 格式 | 依赖 | 用途 |
|---|---|---|
| `html` | Plotly | 交互式离线浏览 |
| `svg` | Kaleido + Chromium/Chrome | 论文矢量图 |
| `png` | Kaleido + Chromium/Chrome | 文档、幻灯片和快速检查 |
| `pdf` | Kaleido + Chromium/Chrome | 排版与归档 |

若浏览器不在系统默认路径，可通过 `BROWSER_PATH` 指定：

```bash
BROWSER_PATH=/path/to/chrome .venv/bin/python your_script.py
```

## 验证

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m compileall -q src scripts
```
