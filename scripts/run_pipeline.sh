#!/bin/bash
# Full pipeline for one cohort, from slides to cell graphs and UNI2-h embeddings.
#   bash scripts/run_pipeline.sh tcga|cptac|uch
# Run from the repository root. Each step is resume-safe. Expect ~1-2 min per slide at N = 2 and
# ~10-15 min per slide at N = 32 on one RTX 3090 Ti (pre-processing dominates the cost).
set -euo pipefail
C=$1; N=${REGIONS:-32}; PY=${PYTHON:-python}; D=data/$C
case $C in
  tcga)  $PY preprocessing/extract_regions_idc.py --series manifests/tcga_idc_series.csv --seed uid \
             --out $D/regions --out_20x $D/regions_20x --tmp $D/_tmp --regions $N
         $PY preprocessing/sr_regions.py --in $D/regions_20x --out $D/regions ;;
  cptac) $PY preprocessing/extract_regions_idc.py --series manifests/cptac_idc_series.csv --seed slide_id \
             --out $D/regions --out_20x $D/regions_20x --tmp $D/_tmp --regions $N
         $PY preprocessing/sr_regions.py --in $D/regions_20x --out $D/regions ;;
  uch)   $PY preprocessing/extract_regions_uch.py --zip data/raw/UCH_BRCA_RS.zip \
             --annotations data/raw/uch_brca_complete.csv --out $D/regions_10x --regions $N
         $PY preprocessing/sr_regions.py --in $D/regions_10x --out $D/regions \
             --model caidas/swin2SR-classical-sr-x4-64 --tile 256 --margin 16 ;;
  *) echo "cohort must be tcga, cptac or uch"; exit 1 ;;
esac
PYTHON=$PY bash preprocessing/run_hovernet.sh $D/regions $D/hovernet
$PY preprocessing/embed_regions.py --regions $D/regions --out $D/fm_emb/uni2h.pt --half
$PY preprocessing/build_region_graphs.py --json_dir $D/hovernet/json --out $D/graphs
echo "PIPELINE DONE $C"
