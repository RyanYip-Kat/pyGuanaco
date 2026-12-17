# Peak2GO：背景感知的 Peak→Gene→GO 富集

本文档对应 `pyguanaco.enrich` 模块的实际实现。算法将 scATAC peak set 映射到
代谢 GO/通路，中间保留 gene 调控层，并提供统一的 `method` 参数：

- `BAG-Peak2GO`：默认方法。Fragment 背景感知、度归一化的 peak→gene 图 +
  regulatory-activity GSEA。
- `Module-Peak2GO`：先对活跃 peak 做共调控模块聚类，再对每个模块做
  gene/GO 富集。
- `TF-mediated`：复用已有 motif 注释与 Positive TF-Regulator 结果，生成
  TF/motif 支持的 peak→gene→GO 富集。

所有计算均为 Python 实现，不依赖 ArchPy、ArchR 或 R 包。

## 1. 数据流

```text
PeakMatrix + fragments.tsv
    ├─ fragment 局部侧翼背景 → peak 可靠性 q_p
    └─ 深度归一化 PeakMatrix → peak 活性
                 ↓
        sparse peak→gene regulatory graph W(p,g)
                 ↓
       degree-normalized gene regulatory score GRS
                 ↓
    RA-GSEA / matched peak null / BH FDR / term redundancy
                 ↓
        metabolic GO enrichment + PathwayActivity
```

Fragment 文件不作为第二份 peak 活性矩阵与 PeakMatrix 相加，而是用于：

1. 估计每个 peak 相对局部侧翼背景和短 fragment 背景的可靠性；
2. 估计 peak set 置换检验的 matched background；
3. 与 fragment `.tbi` 索引联动，只查询 peak 及侧翼区域，不扫描完整文件。

## 2. 模块结构

```text
src/pyguanaco/enrich/
├── __init__.py
├── database.py       # 内置数据库、GMT 读取、物种/类别/ID 审计
├── peak2go.py        # 统一 API、fragment 背景、peak→gene 图、三路线
├── stats.py          # weighted-KS ES、rank-normalized 统计、BH FDR
└── data/
    └── msigmetabolismdb.json.gz

src/pyguanaco/plots/enrich.py
├── plot_peak2go_enrichment
└── plot_peak2go_pathway_activity

scripts/preprocess_msigmetabolismdb.py
```

默认数据库已经预处理好并打包在 `src/pyguanaco/enrich/data/`，运行时不需要
访问仓库根目录的 `msigmetabolismdb/`。

## 3. 内置 msigmetabolismdb

### 3.1 预处理

```bash
.venv/bin/python scripts/preprocess_msigmetabolismdb.py
```

预处理产物为 `msigmetabolismdb.json.gz`，保留：

- species：human / mouse；
- collection：BP / CC / MF / KEGG / REACTOME；
- term id、display name、source identifier 和 gene symbols；
- 原始 `db_manifest.json` 与每个 collection 的数量摘要。

当前内置数据库规模：

| Species | BP | CC | MF | KEGG | REACTOME | 合计 |
|---|---:|---:|---:|---:|---:|---:|
| human | 2061 | 139 | 519 | 844 | 1839 | 5402 |
| mouse | 2087 | 129 | 526 | — | 1333 | 4075 |

human 共 18,067 个唯一基因，其中 98.75% 可匹配当前 GENCODE 注释，全部
term 至少有一个注释基因。跨类别存在重名 term，因此主键采用
`collection:term_id`，不能只用 `term_name` 去重。mouse 没有 KEGG 文件，
显式请求 `categories=("KEGG",)` 时会给出明确错误。

### 3.2 加载

```python
from pyguanaco.enrich import load_msigmetabolismdb

database = load_msigmetabolismdb(
    species="auto",                  # 可从 adata.uns["genome"] 推断
    categories=("BP", "KEGG"),
    adata=atac_adata,
    min_size=5,
    max_size=500,
)
```

也可以传入：

- 原始 `msigmetabolismdb` 目录；
- 单个 `.gmt` / `.gmt.gz`；
- 预处理的 `.json.gz`；
- 或直接向 `run_peak2go_enrichment(..., gene_sets={...})` 传自定义映射。

## 4. Fragment 背景与 Peak 活性

### 4.1 快速 fragment 读取

Fragment 背景复用现有 `FragmentIndex` / `iter_fragment_regions()`：

- 有 `.tbi` 时使用 Tabix 区域读取；
- 区域数超过阈值时自动使用现有 `tabix -R` 快速路径；
- 多区域可通过 `fragment_threads` 并行；
- 无索引时回退现有流式区域过滤，不引入新的扫描器。

只查询选中 peak 及两侧等宽 flanking windows。默认：

- `fragment_background_gap=1000`；
- `nfr_length=147`；
- `fragment_threads=1`。

### 4.2 Peak reliability `q_p`

对每个 peak `p`，分别统计：

- peak 与左右侧翼中的 fragment endpoint 密度；
- peak 与左右侧翼中的短 fragment（`<=147 bp`）密度。

```text
E_p   = log2(peak_endpoint_density / flank_endpoint_density)
NFR_p = log2(peak_short_density / flank_short_density)
evidence_p = 0.65 * tanh(E_p) + 0.35 * tanh(NFR_p)
q_p = clip(1 + 0.75 * evidence_p, 0.25, 1.75)
```

`q_p` 是 peak 可靠性的有界乘数，不替代 PeakMatrix。

### 4.3 PeakMatrix 归一化

`PeakMatrix` 使用：

```text
A(c,p) = log1p(10,000 * X(c,p) / total_counts(c))
```

若显式传入 `peaks`：

- 名称、索引、Boolean mask 或 `{peak: score}` 均可；
- 无显式 score 时，使用该 peak 的归一化平均可及性；
- 最终 peak 权重 = peak score × `q_p`。

若使用 `group_by` 自动选峰，则按组均值相对其余细胞的差值选出每个组的
`n_top_peaks` 个正向 peak。

## 5. Peak→Gene 调控图

对每个 gene TSS 与候选 peak summit：

```text
w(p,g) = exp(-distance(p,g) / d0_g)
         × region_weight(p,g)
         × prior(p,g)
```

默认参数：

| 参数 | 默认值 |
|---|---:|
| `max_dist` | 100,000 bp |
| `distance_decay` | 10,000 bp |
| `metabolic_distance_decay` | 20,000 bp |
| `promoter_upstream` / `promoter_downstream` | 2000 / 2000 bp |
| `promoter_weight` | 2.0 |
| `gene_body_weight` | 1.2 |
| `distal_weight` | 1.0 |

Region weight 是 **edge-specific**：按当前 gene 的 promoter/gene body 与
peak interval 的实际重叠位置确定，而不是把同一个 peak 固定归为单一类别。

可选先验：

- `use_peak2gene_links=True`：复用 `adata.uns["peak2gene_links"]` 的正相关
  结果，把对应 edge 权重乘上 `1 + 0.5 × max(correlation, 0)`；
- `coaccessibility_diffusion > 0`：复用 `adata.uns["co_accessibility"]`，
  对 peak 权重做邻接归一化随机游走扩散。

同一 gene symbol 若对应多个 annotation record，先在 column 层聚合，避免
重复 gene ID 造成重复计数。

真实数据中，10/20/50/100 kb 内可覆盖的代谢库基因分别为
13,792 / 14,673 / 15,734 / 16,571 个。因此默认采用 20 kb 代谢专用衰减
尺度加 100 kb 最大范围，而不是无差别硬截断。

## 6. 度归一化 Gene Regulatory Score

直接将关联 peak 相加会偏向连接数更多的基因。实现中先构造全 peak
activity vector `a_p`（未选 peak 为 0），再计算：

```text
S_g = Σ_p a_p * w(p,g)
E_g = (Σ_p w(p,g)) * mean(a)
Var_g = (Σ_p w(p,g)^2) * var(a)

GRS_g = (S_g - E_g) / sqrt(Var_g + ε)
```

若 `var(a)` 接近 0，则回退为加权 L2 归一化：

```text
GRS_g = S_g / sqrt(Σ_p w(p,g)^2 + ε)
```

无 edge 的 gene 不进入富集 background。GO term 仅在“数据库中且被当前
peak→gene 网络覆盖”的 gene universe 上检验。

## 7. RA-GSEA 与显著性

### 7.1 排序和 effect size

基因按 `GRS` 从高到低排序。对每个 term 计算正方向 weighted-KS：

- 命中基因按 `|GRS|` 加权；
- 未命中基因按 `1 / n_miss` 扣减；
- 最大 running deviation 为 `ES`；
- 最大偏离之前的命中基因为 `leading_edge_genes`。

### 7.2 Matched 置换 null

BAG 与 TF 路线使用背景保持的 peak permutation：

- selected peak 被移除后，从其余 peak 中匹配抽样；
- 匹配分层由 peak width、平均可及性和 nearest-TSS distance 组成；
- 保持 selected peak 数及权重分布；
- 对每条置换重新计算 GRS 和 term score。

三条路线均使用 matched peak permutation；无可用背景 peak 时才回退
gene-label permutation。

### 7.3 p 值和 FDR

经验 p 值：

```text
p_emp = (1 + Σ [null_score >= observed_score]) / (n_perm + 1)
```

经验 p 在大型 GMT 库上存在分辨率下限，因此最终显著性使用 null 均值和
标准差计算 `NES`，并以自由度为 `n_perm - 1` 的 t 尾概率给出 `pvalue`：

```text
NES = (observed_score - null_mean) / effective_null_sd
pvalue = t.sf(NES, df = n_perm - 1)
```

`effective_null_sd` 不低于 term 权重平方和的理论标准差，避免极小置换方差
导致 NES 被放大。输出同时保留 `pvalue`、`pvalue_empirical`、`padj`。
所有 tested term 做 BH FDR。

GO/通路冗余通过基因集合 Jaccard 聚类控制：

- 默认 `redundancy_threshold=0.7`；
- 仅对 `redundancy_top_n` 个最优 term 进行聚类；
- 输出 `representative` 和 `redundancy_cluster`。

## 8. 统一 API 与三种方法

### 8.1 默认 BAG-Peak2GO

```python
from pyguanaco.enrich import run_peak2go_enrichment

result = run_peak2go_enrichment(
    adata,
    group_by="Clusters",
    groups=["T cells"],
    method="BAG-Peak2GO",
    categories=("BP", "KEGG", "REACTOME"),
    min_set_size=5,
    max_set_size=500,
    n_top_peaks=2000,
    n_permutations=100,
    fragment_threads=4,
)
```

也可以直接输入 peak set：

```python
result = run_peak2go_enrichment(
    adata,
    peaks={"chr1:1000-1200": 3.2, "chr1:5000-5400": 1.8},
    method="BAG-Peak2GO",
)
```

### 8.2 Module-Peak2GO

```python
module_result = run_peak2go_enrichment(
    adata,
    group_by="Clusters",
    groups=["T cells"],
    method="Module-Peak2GO",
    n_modules=10,
    module_peaks=2000,
)
```

实现步骤：

1. 在选中的 peak union 上做 KMeans；
2. 若存在多个细胞 group，使用 peak × group 平均可及性作为聚类特征；
3. 否则使用最多 200 个细胞的归一化 peak 活性 profile；
4. 每个 module 内计算 gene score 并单独富集；
5. 结果通过 `module` 和 `module_membership` 保留归属。

### 8.3 TF-mediated

```python
tf_result = run_peak2go_enrichment(
    adata,
    peaks=peak_set,
    method="TF-mediated",
    motif_annotation="Motif",
    use_positive_tfs=True,
)
```

Motif 部分全部复用现有 API：

- `add_motif_annotations()`：缺失时生成 `varm["Motif_matches"]`；
- `get_matches()` / `get_peak_annotation()`：读取 match 与 TF 名称；
- `get_positive_tf_regulators()`：存在时只使用 positive TF；
- 若没有 positive motif 命中，自动回退全部 motif 并记录 `tf_filter`。

TF 路线将包含 active motif 的 selected peaks 过滤出来，并按
`1 + log1p(motif_count)` 加权。Enrichment 表的 `tf_names` 列给出每个
term 的 leading-edge gene/peak 上支持最强的 TF。

该路线输出的是 **TF–peak–gene 候选调控证据**，没有外部 TF-target 先验时
不应解释为已证实的因果 TF→target 关系。

### 8.4 批量 marker-peak 脚本

`peak_enrich_go.py` 将完整流程串起来：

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

流程：

1. `get_marker_features(..., use_matrix="PeakMatrix")` 对全部 peak 做组间
   Wilcoxon 差异分析；
2. 每个 group 按 `FDR`、`Log2FC`、`Mean` 排序，优先保留正向 marker，
   取前 `n_peaks` 个 peak；
3. 将 `{group: {peak: Log2FC weight}}` 一次传入统一
   `run_peak2go_enrichment()`，依次运行 BAG、Module、TF 三种方法；
4. 保存每个方法的 enrichment 表、单细胞 pathway activity、dotplot；
5. 对 Module 路线按每个 `(group, term_id)` 保留最优 module，再与
   BAG/TF 比较：
   - top-term Jaccard；
   - 共享 term 数；
   - NES Spearman 秩相关；
   - 最小 FDR 与显著 term 数。

默认输出：

```text
output/atac/enrich/
├── peak_markers_top100.csv
├── peak_markers_summary.csv
├── enrichment_bag.csv
├── enrichment_module.csv
├── enrichment_tf.csv
├── method_comparison.csv
├── top_terms_comparison.csv
├── peak_enrich_go.h5ad
├── peak_enrich_go_manifest.json
└── figures/
    ├── peak_markers_top20.png
    ├── peak2go_bag_dotplot.png
    ├── peak2go_module_dotplot.png
    ├── peak2go_tf_dotplot.png
    ├── peak2go_*_pathway_activity.png
    └── peak2go_method_comparison.png
```

脚本同样支持 `--database-dir`、`--categories`、`--species` 及 enrich 公共
参数；输入 H5AD 中三个方法的结果分别保存在
`uns["Peak2GO_BAG"]`、`uns["Peak2GO_Module"]`、`uns["Peak2GO_TF"]`。

## 9. 单细胞 PathwayActivity

对富集结果中最高的 `max_pathway_terms` 个 term：

1. 取对应 program 的 active peaks；
2. 用归一化 PeakMatrix 乘以 peak 静态权重和 peak→gene graph；
3. 对候选 term 基因做跨细胞 z-score；
4. term activity = `Σ z_gene / sqrt(n_term_genes)`。

结果存入：

```python
adata.obsm["Peak2GOPathwayActivity"]     # cells × selected pathways
adata.uns["Peak2GOPathway_names"]
```

单细胞活性用于细胞亚群、轨迹和条件比较；它不是额外一次独立 enrichment
p 检验。

## 10. 返回值和 AnnData 存储

`run_peak2go_enrichment()` 返回：

| Key | 内容 |
|---|---|
| `method` | 规范化方法名 |
| `enrichment` | term × program 富集结果 |
| `gene_scores` | gene × program 的 GRS |
| `module_membership` | Module 路线的 peak → module 映射 |
| `pathway_activity` | cell × top pathway 活性 DataFrame |
| `network` | 仅 `return_network=True` 时返回 peak→gene edge 表 |
| `params` | 参数、fragment 背景、peak set 与 network 摘要 |
| `database` | species、category、term/基因数量摘要 |

同时写入：

```python
adata.uns["Peak2GO"]
adata.obsm["Peak2GOPathwayActivity"]
adata.uns["Peak2GOPathway_names"]
```

可用 `get_peak2go_results(adata)` 重新读取。

## 11. 可视化

```python
from pyguanaco import (
    plot_peak2go_enrichment,
    plot_peak2go_pathway_activity,
)

fig = plot_peak2go_enrichment(result, n=20)
activity_fig = plot_peak2go_pathway_activity(
    adata,
    group_by="Clusters",
    top_n=20,
)
```

- `plot_peak2go_enrichment`：单 program 显示 NES + FDR；多 program 显示
  term × group/module dotplot。
- `plot_peak2go_pathway_activity`：显示细胞或 group 的 pathway activity
  热图。

## 12. 与最初方案的调整

当前实现相对早期 `peak2go.md` 方案做了以下方法学修正：

1. Fragment 只用于背景/可靠性，不与 PeakMatrix 重复相加；
2. 不使用全局 `Spec_p` 乘进单细胞活性；
3. region weight 在 peak→gene edge 层按 gene 方向与结构计算；
4. GRS 用背景均值和方差做度归一化；
5. 不对每个 term 修改 GRS 排序；冗余和 term 权重只作用在 term 层；
6. permutation p 之外增加 t-tail p，解决大 GMT 库的经验 p 分辨率问题；
7. motif/TF 作为可选机制证据，不把 motif 阳性直接解释为因果调控。

## 13. 验证

当前测试覆盖：

- 内置 human/mouse 数据库加载、缺失 KEGG 类别与跨类别重名 term；
- 手算 fixture 上的 fragment reliability 与 peak→gene edge；
- 默认 BAG、Module-Peak2GO、TF-mediated 三条路线；
- group marker 自动选峰；
- matched peak null 与解析 tail p；
- indexed fragment 路径不触发全量扫描；
- 结果写回 AnnData 与读取；
- 富集图与公开导出。

真实 5,159-cell × 67,315-peak 数据上的冒烟结果：

- BAG 约 5 秒；
- Module 约 6 秒；
- TF-mediated 约 4 秒；

该计时对应单 group、300 个 top peaks、KEGG 类别与 16 次置换，仅用于确认
实现可运行，不代表所有参数组合的固定耗时。
