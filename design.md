# `pyguanaco` 可实现设计文档

**版本**：0.1-draft  
**目标**：将 GUANACO 中被验证有效的可视化决策——**感知校正的点图、矩阵与基因组轨道的双视图语义、色盲友好色图、内联统计注释**——固化为可导入、可组合的 Python 绘图原语，使脚本化流程能够复现 GUANACO 的解释力，同时不强制引入 Dash 运行时。


## 1. 设计目标与非目标

### 1.1 目标

- **感知校正内置于绘图层**：点图的大小与颜色映射遵循感知均匀原则，默认提供精确值可追溯性（tooltip 或标注），而非留给用户手动调整。
- **双视图共享数据契约**：表达矩阵视图与基因组轨道视图操作同一批细胞、同一套元数据，使“调控位点 ↔ 基因表达”的关联在程序化工作流中可被查询和复用。
- **纯函数绘图层**：每个 `plot_*` 函数接收数据对象和参数，返回自包含的 `Figure` 对象，零全局状态，可独立保存、组合或嵌入 Dashboard。这一原则直接借鉴 scPyviewer 的架构：绘图与数据层不含框架代码，保持可单元测试和可复用。
- **MuData 优先但 AnnData 兼容**：原生支持 RNA + ATAC 的联合视图，同时不增加单模态用户的认知负担。

### 1.2 非目标

- 不是 GUANACO Dash 应用的 Python 复刻。`pyguanaco` 不负责交互式会话管理、lasso 选择或 GUI 状态持久化。
- 不承诺 **igv.js 级别的实时交互式基因组轨道**作为核心功能。GUANACO 自身已承认 igv.js via DashBio 不暴露选择事件，跨视图动态联动受限。`pyguanaco` 通过**共享选择状态对象**在函数调用层面实现联动，而非依赖 GUI 事件。


## 2. 包结构

```
pyguanaco/
├── pyproject.toml
├── src/pyguanaco/
│   ├── __init__.py              # 公开 API 重导出
│   ├── data/
│   │   ├── adapter.py           # SingleCellView：AnnData/MuData 统一适配
│   │   └── selection.py         # CellSelection：跨视图共享的选择状态
│   ├── plots/
│   │   ├── embedding.py         # 嵌入散点图
│   │   ├── dot.py               # 感知校正点图（核心）
│   │   ├── matrix.py            # 表达矩阵视图
│   │   ├── violin.py            # 小提琴图（含统计注释）
│   │   ├── track.py             # 基因组轨道（静态 + 交互双模式）
│   │   └── _perceptual.py       # 感知校正公用算法
│   ├── stats/
│   │   └── inline.py            # 4 种统计模式 + 伪批量回退
│   ├── compose/
│   │   ├── layout.py            # 多图拼合
│   │   └── report.py            # HTML 报告生成
│   ├── palettes/
│   │   └── __init__.py          # 96 连续 + 30 离散色图
│   └── io/
│       └── export.py            # SVG/PNG/PDF 导出，保留矢量文本
└── tests/
```


## 3. 数据适配层：`SingleCellView`

### 3.1 设计契约

`SingleCellView` 是 `pyguanaco` 内部唯一的“数据真相源”。所有绘图函数只依赖它，不直接接触 `AnnData` 或 `MuData`。适配器需要解决三个核心问题：**嵌入坐标的定位、表达矩阵的惰性提取、基因组轨道数据的存在性判断**。

```python
class SingleCellView:
    """
    统一视图对象。内部持有 AnnData 或 MuData，
    对外暴露 modality-agnostic 的访问接口。
    """
    def __init__(
        self,
        data: AnnData | MuData,
        modality: str | None = None,   # MuData 时指定，如 "rna"
        embedding_key: str = "X_umap",
    ):
        ...
```

### 3.2 核心属性与方法

| 成员 | 返回类型 | 说明 |
|---|---|---|
| `embedding` | `np.ndarray (n_cells, 2)` | 从 `data.obsm[embedding_key]` 提取，MuData 时优先从根 `obsm` 查找 |
| `obs` | `pd.DataFrame` | 细胞元数据，MuData 时返回根 `obs`（共享观测） |
| `var_names` | `pd.Index` | 当前 modality 的基因/峰名称 |
| `expression(genes)` | `sparse.spmatrix \| np.ndarray` | **惰性提取**：仅在绘图需要时索引 `data[:, genes].X`，不将全矩阵物化 |
| `has_genome_track()` | `bool` | 检查是否存在 `atac` modality 或 `data.uns["genome"]` 配置 |
| `peak_matrix()` | `sparse.spmatrix \| None` | 从 ATAC modality 提取峰 × 细胞矩阵 |
| `genome_info()` | `dict \| None` | 返回 `{genome, chrom_sizes, peaks_bed}` 等元信息 |

**惰性提取的工程意义**：GUANACO 的低内存优势来自部分/延迟加载。`expression()` 应当使用 `AnnData` 的视图切片语义（`data[:, genes]` 返回视图而非副本），并在内部缓存最近一次提取的基因子集，避免同一基因在多个绘图函数中被反复索引。

**MuData 适配策略**：当 `data` 是 `MuData` 时，`SingleCellView` 的 `obs` 指向根观测表（共享细胞元数据），`var_names` 和 `expression()` 指向 `modality` 对应的 `mod`。`peak_matrix()` 固定从 `"atac"` modality 提取（若存在）。这样，RNA 点图和 ATAC 峰轨道共享同一个 `obs` 索引，跨模态细胞对齐由 MuData 的根 `obs` 保证。


## 4. 感知校正算法：`_perceptual.py`

这是 `pyguanaco` 区别于普通 `scanpy.pl.dotplot` 的核心算法层。GUANACO 明确指出点图存在**感知偏差**，并通过 tooltip 显示精确值来校正。`pyguanaco` 将这一原则**前移到映射函数本身**。

### 4.1 大小映射：感知均匀的 `sqrt` 缩放

点图中点的大小编码**表达细胞比例**。线性映射在低比例区间（0–10%）产生的大小差异在视觉上几乎不可分辨，而高比例区间（80–100%）的差异被过度放大。`pyguanaco` 默认对比例做 `sqrt` 变换后再映射到半径：

$$
r(f) = r_{\min} + (r_{\max} - r_{\min}) \cdot \sqrt{f}, \quad f \in [0, 1]
$$

其中 $f$ 是组内检出比例。这一选择使低比例区间的视觉差异被适度放大，与 GUANACO 的“自动缩放点的大小以提升低表达比例基因的可见性”一致。用户可通过 `dot_scale` 参数切换为 `"linear"`（完全不缩放）、`"sqrt"`（默认）或 `"log1p"`（更激进的低比例展开）。

```python
def scale_dot_radius(
    fraction: np.ndarray,
    r_min: float = 2.0,
    r_max: float = 14.0,
    method: Literal["linear", "sqrt", "log1p"] = "sqrt",
) -> np.ndarray:
    if method == "linear":
        return r_min + (r_max - r_min) * fraction
    if method == "sqrt":
        return r_min + (r_max - r_min) * np.sqrt(np.clip(fraction, 0, 1))
    if method == "log1p":
        # log1p 在 f=0 时为 0，f=1 时为 log(2)，归一化后映射
        t = np.log1p(fraction) / np.log(2)
        return r_min + (r_max - r_min) * t
```

### 4.2 颜色映射：按基因标准化 + 截断

GUANACO 的点图支持**按基因或按簇标准化**。`pyguanaco` 的默认行为与 `scanpy` 的 `standard_scale="var"` 语义对齐：对每个基因，在所有组均值上计算 z-score，使同一基因沿不同簇的颜色可比较，而**不同基因的深色点不直接比较绝对表达量**。

```python
def standardize_by_gene(
    group_means: pd.DataFrame,        # index=group, columns=gene
    clip: float | None = 2.5,         # 截断 z-score 以抑制极端值
) -> pd.DataFrame:
    mu = group_means.mean(axis=0)
    sd = group_means.std(axis=0).replace(0, np.nan)
    z = (group_means - mu) / sd
    if clip is not None:
        z = z.clip(-clip, clip)
    return z
```

`clip` 参数的默认值 `2.5` 是针对“一个极端高表达亚群拉爆 z-score 量程”这一典型问题的防护：若不截断，某个亚群的 z-score 可达 +4 以上，而真正中等富集的簇反而被压到负值。`pyguanaco` 在文档中明确标注：当 `clip=None` 时，颜色映射不截断，但用户应在图注中说明绝对 z-score 的可比性受限。

### 4.3 精确值可追溯性

当 `show_values=True` 时，`plot_dot` 在每个点附近以极小字号标注**组均值**（颜色对应的原始值）和**检出比例**（大小对应的原始值）的数值摘要，或在返回的 `Figure` 中附加自定义 `hovertemplate`（Plotly 模式）。这直接对应 GUANACO 的“tooltip overlays display exact expression values”设计。在静态导出（SVG/PNG）中，标注以矢量文本形式保留，可被后期编辑。


## 5. 绘图原语层

### 5.1 `plot_dot`：核心函数

```python
def plot_dot(
    view: SingleCellView,
    genes: list[str],
    groupby: str,
    *,
    scale_by: Literal["gene", "group", "none"] = "gene",
    dot_scale: Literal["linear", "sqrt", "log1p"] = "sqrt",
    color_clip: float | None = 2.5,
    cmap: str = "pyguanaco_zscore",
    show_values: bool = False,
    group_order: list[str] | None = None,
    gene_order: list[str] | None = None,
    **kwargs,
) -> go.Figure:
```

**计算流程**（伪代码）：

```
1. expr = view.expression(genes)                      # 惰性提取
2. groups = view.obs[groupby]                         # 细胞分组
3. group_means = 按 groups 对 expr 取均值 → DataFrame (n_groups × n_genes)
4. fractions = 按 groups 对 (expr > 0) 取均值 → DataFrame
5. if scale_by == "gene":
       color_values = standardize_by_gene(group_means, clip=color_clip)
   elif scale_by == "group":
       color_values = standardize_by_group(group_means, clip=color_clip)
   else:
       color_values = group_means
6. radii = scale_dot_radius(fractions, method=dot_scale)
7. 构造 Plotly scatter：x=gene, y=group, marker.size=radii, marker.color=color_values
8. if show_values:
       附加 hovertemplate 或文本标注，包含 mean 和 fraction 的精确值
9. return go.Figure
```

**`group_order` / `gene_order`**：允许用户显式指定行列顺序（对应 GUANACO 的“interactive reordering of rows and columns”的静态等价物）。不指定时，`group_order` 按 `groupby` 的类别顺序，`gene_order` 按输入顺序。

### 5.2 `plot_embedding`

```python
def plot_embedding(
    view: SingleCellView,
    color: str | np.ndarray,          # 基因名或元数据列名，或直接传向量
    *,
    cmap: str = "pyguanaco_continuous",
    point_size: float = 3.0,
    selection: CellSelection | None = None,
    **kwargs,
) -> go.Figure:
```

当 `color` 是基因名时，内部调用 `view.expression([color])` 并提取第一列；当 `selection` 提供时，选中的细胞以更高不透明度或边缘色高亮，未选中的细胞降低不透明度。这是 `pyguanaco` 实现**跨视图联动**的方式：用户先在 UMAP 上通过某种外部逻辑（如脚本中的阈值筛选）生成 `CellSelection`，再传入 `plot_embedding` 和 `plot_dot`，两图共享同一组高亮细胞。

### 5.3 `plot_matrix`

对应 GUANACO 的 matrix view，用于在**不依赖细胞比例**的情况下展示表达模式。实现为**基因 × 组**的热图，每个单元格是组内平均表达（或标准化后的值），不编码检出比例：

```python
def plot_matrix(
    view: SingleCellView,
    genes: list[str],
    groupby: str,
    *,
    scale_by: Literal["gene", "group", "none"] = "gene",
    cmap: str = "pyguanaco_zscore",
    **kwargs,
) -> go.Figure:
```

与 `plot_dot` 共享 `group_means` 计算逻辑，但不计算 `fractions`，也不做 `sqrt` 大小映射。两者的并置（`compose.layout`）可以呈现 GUANACO 双视图的“矩阵 vs 点图”对比语义。

### 5.4 `plot_violin`

```python
def plot_violin(
    view: SingleCellView,
    gene: str,
    groupby: str,
    *,
    stats_mode: Literal["none", "mode1", "mode2", "mode3"] = "none",
    selection: CellSelection | None = None,
    **kwargs,
) -> go.Figure:
```

小提琴图是 GUANACO 内联统计的主要载体。当 `stats_mode != "none"` 时，`plot_violin` 调用 `stats.inline` 模块，在图中以**括号 + 标注**的形式呈现组间比较结果。`selection` 传入时，只对选中细胞绘制分布。


## 6. 统计模块：`stats/inline.py`

GUANACO 支持**四种统计模式**，全部基于 SciPy 和 statsmodels 实现。`pyguanaco` 的统计模块不应只返回一个裸 p 值，而应返回**可追溯的统计结果对象**，其中包含检验名称、模型公式、校正后 p 值（如适用）和效应量。

### 6.1 四种模式的契约

| 模式 | 适用场景 | 默认检验 | 返回字段 |
|---|---|---|---|
| `mode1` | 单 metadata 变量，两组 | Mann–Whitney U | `test`, `statistic`, `pvalue`, `pvalue_corrected` |
| `mode1` | 单 metadata 变量，多组 | Kruskal–Wallis | 同上 |
| `mode2` | 子组内的分面比较 | 每组内独立执行 mode1 | `facets: list[StatResult]` |
| `mode3` | 线性模型 + 混杂因素 | `expression ~ obs1 + obs2` | `formula`, `params`, `pvalues` |
| `mode4` | 混合效应模型 | `expression ~ obs1 + (1\|obs2)` | `formula`, `params`, `pvalues` |

**伪批量回退**：当细胞数过多或分布极度偏斜时，GUANACO 提供 pseudo-bulk 回退。`pyguanaco` 在 `mode1`/`mode2` 中增加 `pseudo_bulk: bool = False` 参数：若为 `True`，先按 `obs` 中的样本 ID（需用户指定 `sample_key`）聚合细胞，再在样本均值上执行检验。返回值中标注 `"pseudo_bulk": True`，提醒读者推断层级已改变。

### 6.2 统计结果的绘图挂载

`plot_violin` 在 `stats_mode` 非 `"none"` 时，调用 `stats.inline.run_test()` 获得 `StatResult`，然后：

- 在对应组对的 y 轴上方绘制**比较括号**；
- 在括号上方标注 **p 值或校正后 p 值**（若 `pvalue_corrected` 存在则优先使用）；
- 当 `mode3`/`mode4` 时，在图的角落以**小字号注释**显示模型公式和关键系数的 p 值，不绘制括号（因为模型比较不是简单的两两比较）。

**审计友好性**：`StatResult` 对象可以被 `io.export` 序列化为 JSON，记录每次统计调用的确切检验、公式和参数，对应 GUANACO 社区对“analysis-logging export”的改进建议。


## 7. 基因组轨道视图：`plots/track.py`

这是 `pyguanaco` 设计中最需要审慎权衡的模块。GUANACO 使用 igv.js 实现交互式轨道，但 igv.js via DashBio **不暴露选择事件**，跨视图联动受限。`pyguanaco` 提供两条路径，由 `mode` 参数控制。

### 7.1 `mode="static"`（默认）：峰热图 / 区域信号轨道

不依赖 JavaScript，纯 Plotly/Matplotlib 生成。输入为 `SingleCellView`（含 ATAC 数据）和一个基因组区间（`chrom`, `start`, `end`）。

**核心算法**：

```
1. 从 view.peak_matrix() 获取峰 × 细胞矩阵（稀疏）
2. 筛选与目标区间重叠的峰（需 peaks_bed 提供 chrom/start/end）
3. 按用户指定的 groupby 对细胞分组，计算每个峰在每个组中的平均可及性
4. 生成 峰 × 组 热图：
       x 轴 = 基因组坐标（每个峰映射到一个区间条带）
       y 轴 = 组
       颜色 = 标准化后的平均可及性
5. 在热图下方绘制基因结构轨道（从 GTF/BED 提取 exon/intron 坐标）
6. 若存在 JASPAR motif 注释（可选），在峰上方以标记点标出 motif 位置
7. return go.Figure
```

这一设计保留了 GUANACO 的核心解释力——**在基因组坐标上下文中比较细胞群之间的可及性差异**——但以静态热图替代了 igv.js 的交互式轨道。对于脚本化分析和论文图件，这通常已足够；且热图可以精确控制色标和坐标轴，更适合出版。

### 7.2 `mode="interactive"`：封装 `dash_bio.Igv`

仅当用户显式请求且环境中安装了 `dash-bio` 时可用。`plot_track(mode="interactive")` 返回一个** Dash 组件包装对象**，包含 `dash_bio.Igv` 实例及其 tracks 配置，但**不创建 Dash 应用**。用户需要在自己的 Dash 布局中使用该组件。

```python
def plot_track(
    view: SingleCellView,
    locus: str | tuple[str, int, int],
    *,
    mode: Literal["static", "interactive"] = "static",
    groupby: str | None = None,
    group_order: list[str] | None = None,
    **kwargs,
) -> go.Figure | IgvComponentWrapper:
```

**关于跨视图联动**：`pyguanaco` 不承诺 `mode="interactive"` 下的动态选择事件。如果用户需要“在轨道上选峰 → 高亮表达矩阵中的对应细胞”，推荐的工作流是：在 Python 中通过 `CellSelection` 定义选择，分别传入 `plot_embedding`、`plot_dot` 和 `plot_track`（static 模式）。这完全在函数调用层面实现，不依赖 GUI 事件。


## 8. 色图系统：`palettes/`

GUANACO 提供 **96 种连续色图和 30 种离散色图**，并强调色盲友好。`pyguanaco` 的色图系统需要做到**名称稳定、可发现、色盲安全**。

### 8.1 推荐实现策略

- **连续色图**：以 `pyguanaco_` 为前缀，注册到 `matplotlib.colormaps`。至少包含：
  - `pyguanaco_zscore`：默认用于 z-score 点图/矩阵图（蓝–白–红，感知均匀，RdBu_r 的色盲友好变体）；
  - `pyguanaco_continuous`：默认用于嵌入图连续着色（viridis 类感知均匀色图）；
  - `pyguanaco_diverging`：用于需要零中心对称的发散场景。
- **离散色图**：以 `pyguanaco_discrete_01` … `pyguanaco_discrete_30` 命名，基于 ColorBrewer 的 Set1/Set2/Paired 及 Paul Tol 的色盲安全方案。
- **可发现性**：提供 `pyguanaco.palettes.list_colormaps()` 返回所有可用名称及预览缩略图（Matplotlib Figure）。

**不在 v0.1 中追求 96+30 的精确数量复刻**。色图的价值在于**默认值正确**和**命名可追溯**，而非数量。如果后续需要与 GUANACO 的色图库完全对齐，可以将色图定义提取为 JSON 资源文件，以数据驱动方式注册。


## 9. 组合与导出

### 9.1 `compose/layout.py`

```python
def stack(
    figures: list[go.Figure],
    *,
    ncols: int = 1,
    shared_legend: bool = True,
    **kwargs,
) -> go.Figure:
```

将多个 `pyguanaco` Figure 拼合为单个 Figure。关键实现细节：Plotly 的 `make_subplots` 不直接支持合并已有 Figure 的 traces，因此 `stack` 需要**提取每个 Figure 的 data 和 layout，重新在 subplot 网格中注册**。共享图例通过去重 `legendgroup` 实现。

### 9.2 `io/export.py`

```python
def save(
    fig: go.Figure,
    path: str,
    *,
    format: Literal["svg", "png", "pdf", "html"] = "svg",
    dpi: int = 300,
    **kwargs,
) -> None:
```

- **SVG/PDF**：使用 `fig.write_image(path, format=format, scale=dpi/72)`，保留矢量文本（需 `kaleido` 依赖）。
- **HTML**：`fig.write_html(path, include_plotlyjs="cdn")`，适用于交互式分享。
- **静态标注的文本保留**：`show_values=True` 的数值标注以 Plotly `annotation` 对象添加，在 SVG 导出中成为独立文本节点，可在 Illustrator/Inkscape 中编辑。


## 10. 依赖与打包

```toml
[project]
name = "pyguanaco"
requires-python = ">=3.10"
dependencies = [
    "anndata>=0.10",
    "numpy>=1.26",
    "pandas>=2.1",
    "scipy>=1.11",
    "plotly>=5.22",
    "matplotlib>=3.8",        # 色图注册与静态备用
    "statsmodels>=0.14",      # mode3/mode4
]

[project.optional-dependencies]
interactive = [
    "dash-bio>=1.0",          # 仅 mode="interactive" 需要
    "mudata>=0.3",            # MuData 适配
]
export = ["kaleido>=0.2"]     # SVG/PDF 导出
```

**核心包不强制引入 `dash` 或 `dash-bio`**。`mode="interactive"` 的基因组轨道是显式 opt-in，用户安装 `pyguanaco[interactive]` 后才可用。这保证了 `pyguanaco` 在纯脚本/Notebook 场景中的轻量性。


## 11. 分阶段实现路线

**Phase 1（核心绘图原语，可独立发布）**
- `SingleCellView`：AnnData 适配，`embedding` / `obs` / `expression` / `has_genome_track`
- `_perceptual.py`：`scale_dot_radius`、`standardize_by_gene`、`standardize_by_group`
- `plot_dot`（含 `dot_scale`、`color_clip`、`show_values`）
- `plot_embedding`
- `palettes`：至少 3 个连续色图 + 若干离散色图，注册到 Matplotlib
- `io.export.save`（SVG/PNG）

**Phase 2（统计与组合）**
- `stats.inline`：mode1 和 mode2 的完整实现 + 伪批量回退
- `plot_violin` 集成统计注释
- `compose.layout.stack`
- `SingleCellView` 的 MuData 适配

**Phase 3（基因组视图与高级统计）**
- `plot_track(mode="static")`：峰热图 + 基因结构轨道
- `stats.inline`：mode3（线性模型）和 mode4（混合效应）
- `plot_track(mode="interactive")`：`dash_bio.Igv` 包装
- `compose.report`：HTML 报告生成

**Phase 4（出版级细节与互操作）**
- 感知校正的自动化标注定位（避免 `show_values` 标签重叠）
- `scanpy` 绘图 API 兼容层（接受 `color`、`groups` 等惯用参数）
- 色图库与 GUANACO 的 96+30 对齐（JSON 驱动）


## 12. 关键工程决策摘要

| 决策 | 理由 |
|---|---|
| **纯函数绘图，返回 Figure** | 借鉴 scPyviewer，保持绘图层可测试、可组合、无框架依赖 |
| **`sqrt` 作为默认点大小缩放** | 感知均匀，直接回应 GUANACO 识别的点图感知偏差 |
| **`color_clip=2.5` 默认** | 防止单个极端亚群拉爆 z-score 量程，使颜色映射稳健 |
| **基因组轨道默认 static** | 避免 igv.js/DashBio 的选择事件限制，同时保留基因组上下文的核心解释力 |
| **`dash-bio` 设为 optional** | 保持核心库轻量，不强制 Dash 运行时 |
| **`StatResult` 携带校正 p 值和公式** | 回应 GUI 探索的多重检验风险，使统计可审计 |
| **`CellSelection` 在函数调用层实现联动** | 规避 igv.js 不暴露选择事件的技术限制，同时提供可复现的跨视图高亮 |


**文档状态**：这份设计文档已经将 GUANACO 的验证性可视化决策分解为**可实现的模块契约、算法伪代码和函数签名**。Phase 1 的四个模块（`SingleCellView`、`_perceptual`、`plot_dot`、`plot_embedding`）可以立即开始编码，不依赖任何尚未确认的外部接口。后续阶段的实现可以在 Phase 1 的数据契约稳定后并行推进。
