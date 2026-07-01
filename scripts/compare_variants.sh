#!/usr/bin/env bash
# Ingest + evaluate every variant from scripts/variants.sh in parallel, each into
# its own collection + indexes, then print a side-by-side metrics summary.
#
# Usage:
#   bash scripts/compare_variants.sh [DATA_FILE]
#   MAX_PARALLEL=3 bash scripts/compare_variants.sh data/documents_10k.json
#
# Notes:
#   - Defaults to the 10k corpus: on the 30-doc curated set the metrics saturate
#     at 1.0, so dimension/quantization differences only show on the large corpus.
#   - Each variant creates 2 Atlas Search indexes and re-embeds the whole corpus
#     (Voyage usage). Keep MAX_PARALLEL low / trim variants on shared tiers.
#   - Per-variant logs land in results/<name>.log; run cleanup_variants.sh after.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/variants.sh

PY="${PYTHON:-.venv/bin/python}"
MAX_PARALLEL="${MAX_PARALLEL:-2}"
DATA="${1:-data/documents_10k.json}"
[ -f "$DATA" ] || { echo "note: $DATA not found; falling back to data/documents.json"; DATA="data/documents.json"; }
mkdir -p results

echo "data=${DATA}  max_parallel=${MAX_PARALLEL}  variants=${#VARIANTS[@]}"
for v in "${VARIANTS[@]}"; do
  read -r name dims quant model qmodel <<< "$v"
  qmodel="${qmodel:-$model}"
  while [ "$(jobs -rp | wc -l)" -ge "$MAX_PARALLEL" ]; do sleep 2; done
  echo "launch  ${name} (dims=${dims} quant=${quant} model=${model} query_model=${qmodel})"
  bash scripts/run_variant.sh "$name" "$dims" "$quant" "$model" "$qmodel" "$DATA" \
      > "results/${name}.log" 2>&1 &
done
wait

echo
echo "===================== SUMMARY ====================="
for v in "${VARIANTS[@]}"; do
  read -r name dims quant model qmodel <<< "$v"
  qmodel="${qmodel:-$model}"
  log="results/${name}.log"
  echo "----- ${name}  (dims=${dims} quant=${quant} model=${model} query_model=${qmodel}) -----"
  if [ -f "$log" ] && grep -q "STANDARD QUERIES" "$log"; then
    grep -A6 "STANDARD QUERIES" "$log"
    grep -E "eval elapsed" "$log" || true
  else
    echo "  FAILED -- see ${log}"; [ -f "$log" ] && tail -3 "$log"
  fi
  echo
done
