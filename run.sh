.venv/bin/python pipeline_atac.py \
  --input testdata/atac/UVR-17-Q-ATAC.h5ad \
  --output-dir output/atac \
  --groupby Clusters \
  --embedding-key X_tsne \
  --motif-set cisbp \
  --motifs GATA1 CEBPA SPI1 PAX5 IRF4 STAT1 NFKB1 EBF1 \
  --n-background 20 \
  --top-n-motifs 8 \
  --gene CEBPA

