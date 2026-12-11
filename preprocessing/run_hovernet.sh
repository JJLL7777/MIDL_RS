#!/bin/bash
# Step 3: HoVer-Net (PanNuke "fast" weights) on every region PNG in IN, writing one JSON per
# region to OUT/json. HoVer-Net's tile mode cannot resume and WIPES <output_dir>/json when it
# starts, so the images are processed in chunks, each written to its own folder and moved into
# OUT/json afterwards: a crash costs at most one chunk and rerunning picks up where it stopped.
#   bash preprocessing/run_hovernet.sh data/tcga/regions data/tcga/hovernet
# Needs third_party/setup_hovernet.sh to have been run. PYTHON and CHUNK can be overridden.
set -u
IN=$1; OUT=$2; CHUNK=${CHUNK:-100}; PY=${PYTHON:-python}
HN=$(cd "$(dirname "${BASH_SOURCE[0]}")/../third_party" && pwd)
mkdir -p "$OUT/json"
while true; do
  todo=()
  for p in "$IN"/*.png; do
    [ -e "$p" ] || continue
    s=$(basename "$p" .png)
    [ -f "$OUT/json/$s.json" ] || todo+=("$p")
    [ ${#todo[@]} -ge $CHUNK ] && break
  done
  [ ${#todo[@]} -eq 0 ] && break
  tmp="$OUT/_chunk"; rm -rf "$tmp" "$OUT/_chunk_out"; mkdir -p "$tmp"
  for p in "${todo[@]}"; do ln -s "$(realpath "$p")" "$tmp/"; done
  echo "[$(date '+%F %T')] chunk of ${#todo[@]} ($(ls "$OUT/json" | wc -l) done)"
  $PY "$HN/hover_net/run_infer.py" \
    --gpu=0 --nr_types=6 --type_info_path="$HN/hover_net/type_info.json" \
    --batch_size=16 --model_mode=fast \
    --model_path="$HN/pretrained/hovernet_fast_pannuke_type_tf2pytorch.tar" \
    --nr_inference_workers=4 --nr_post_proc_workers=8 \
    tile --input_dir="$tmp/" --output_dir="$OUT/_chunk_out/" --mem_usage=0.2 > "$OUT/_last_chunk.log" 2>&1
  rc=$?
  mv "$OUT/_chunk_out/json/"*.json "$OUT/json/" 2>/dev/null
  rm -rf "$OUT/_chunk_out"
  if [ $rc -ne 0 ]; then
    tail -n 5 "$OUT/_last_chunk.log"
    fails=$((${fails:-0} + 1)); echo "chunk failed ($fails), retrying in 60s"
    [ $fails -ge 3 ] && echo "HoVer-Net aborted after 3 failed chunks" && exit 1
    sleep 60
  else fails=0; fi
done
rm -rf "$OUT/_chunk"
echo "HOVERNET DONE $IN"
