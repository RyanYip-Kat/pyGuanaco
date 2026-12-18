.venv/bin/python pipeline_atac.py \
  --input testdata/atac/UVR-17-Q-ATAC.h5ad \
  --output-dir output/atac/pipeline \
  --motif-panel all \
  --top-n-markers 24 \
  --threads 16 \
  --force-motifs
