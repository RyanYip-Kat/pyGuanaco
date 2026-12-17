# Documentation Image Assets

这里的图片是 `README.md` 和 `API_USAGE.md` 使用的稳定快照，均由仓库真实测试
数据生成。重新运行对应脚本后，可从 `output/` 更新这些图片。

| 文档资产 | 来源 | 复现脚本 |
|---|---|---|
| `rna-overview.png` | `output/rna/figures/overview_combined.png` | `pipeline_rna.py` |
| `rna-dotplot.png` | `output/rna/figures/dotplot_markers.png` | `pipeline_rna.py` |
| `rna-violin.png` | `output/rna/figures/violin_cd3d_by_agg.png` | `pipeline_rna.py` |
| `atac-overview.png` | `output/atac/figures/overview_combined.png` | `pipeline_atac.py` |
| `atac-motif-dotplot.png` | `output/atac/de_plots/figures/motif_dotplot.png` | `plots_de_scatac.py` |
| `atac-peak-heatmap.png` | `output/atac/de_plots/figures/peak_marker_heatmap.png` | `plots_de_scatac.py` |
| `genescore-marker-heatmap.png` | `output/atac/de_plots/figures/genescore_marker_heatmap.png` | `plots_de_scatac.py` |
| `genescore-marker-matrix-heatmap.png` | `output/atac/de_plots/figures/genescore_marker_matrix_heatmap.png` | `plots_de_scatac.py` |
| `motif-marker-heatmap.png` | `output/atac/de_plots/figures/motif_marker_heatmap.png` | `plots_de_scatac.py` |
| `motif-marker-matrix-heatmap.png` | `output/atac/de_plots/figures/motif_marker_matrix_heatmap.png` | `plots_de_scatac.py` |
| `positive-tf-regulators.png` | `output/atac/de_plots/figures/positive_tf_regulators.png` | `plots_de_scatac.py` |
| `positive-tf-regulators-volcano.png` | `output/atac/de_plots/figures/positive_tf_regulators_volcano.png` | `plots_de_scatac.py` |
| `atac-motif-footprints.png` | `output/atac/figures/motif_footprints.png` | `pipeline_atac.py` |
| `atac-trajectory-embedding.png` | `output/atac/figures/trajectory_embedding.png` | `pipeline_atac.py` |
| `atac-trajectory-heatmap.png` | `output/atac/figures/trajectory_heatmap.png` | `pipeline_atac.py` |
| `atac-track.png` | `output/atac/figures/track_locus.png` | `pipeline_atac.py` |
| `atac-coaccessibility-browser.png` | `output/atac/co2p2g/figures/coaccessibility_browser_track.png` | `co2p2g_atac.py` |
| `atac-peak2gene-browser.png` | `output/atac/co2p2g/figures/peak2gene_browser_track.png` | `co2p2g_atac.py` |
| `atac-co2p2g-combined.png` | `output/atac/co2p2g/figures/combined_browser_track.png` | `co2p2g_atac.py` |
| `atac-peak2gene-heatmap.png` | `output/atac/co2p2g/figures/peak2gene_heatmap.png` | `co2p2g_atac.py` |
| `atac-peak2go-markers-top20.png` | `output/atac/enrich/figures/peak_markers_top20.png` | `peak_enrich_go.py` |
| `atac-peak2go-bag-dotplot.png` | `output/atac/enrich/figures/peak2go_bag_dotplot.png` | `peak_enrich_go.py` |
| `atac-peak2go-module-dotplot.png` | `output/atac/enrich/figures/peak2go_module_dotplot.png` | `peak_enrich_go.py` |
| `atac-peak2go-tf-dotplot.png` | `output/atac/enrich/figures/peak2go_tf_dotplot.png` | `peak_enrich_go.py` |
| `atac-peak2go-method-comparison.png` | `output/atac/enrich/figures/peak2go_method_comparison.png` | `peak_enrich_go.py` |

真实输入：

- RNA：`testdata/pbmc3k_refdata.h5ad`
- ATAC：`testdata/atac/UVR-17-Q-ATAC.h5ad`

复现全部示例产物：

```bash
.venv/bin/python pipeline_rna.py
.venv/bin/python pipeline_atac.py
.venv/bin/python plots_de_scatac.py
.venv/bin/python co2p2g_atac.py --figure-format html --force
.venv/bin/python peak_enrich_go.py \
  --input output/atac/co2p2g/co2p2g_atac.h5ad \
  --output-dir output/atac/enrich \
  --groupby Clusters \
  --n-peaks 100 \
  --figure-format png
```
