python process_10x_atac_aggr.py --qc-dir output/atac_aggr/qc --run-qc --qc-threads 8 --qc-min-frags 3162  --qc-max-frags 31623 


.venv/bin/python pipeline_atac.py \
  --input testdata/atac/UVR-17-Q-ATAC.h5ad \
  --output-dir output/atac/pipeline \
  --motif-panel all \
  --top-n-markers 24 \
  --threads 16 \
  --force-motifs




.venv/bin/python pipeline_atac.py \
  --input testdata/atac/UVR_aggr_atac.h5ad \
  --output-dir output/atac_aggr/pipeline \
  --run-harmony \
  --batch_column sample \
  --motif-panel all \
  --top-n-markers 24 \
  --threads 16 \
  --force-motifs
