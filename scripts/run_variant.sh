#!/usr/bin/env bash
# Ingest one embedding/index variant into its OWN collection + indexes, then
# evaluate it. Every variant-specific setting is passed via environment, so the
# existing config.py / ingest.py / eval.py run unchanged. Exported shell vars
# take precedence over .env (load_dotenv does not override the environment).
#
# Usage: bash scripts/run_variant.sh <name> <dims> <quant> <model> [query_model] [data_file]
#   query_model defaults to <model> (symmetric retrieval); pass a cheaper same-family
#   model (e.g. voyage-4-lite) for asymmetric retrieval, or "-" to keep it symmetric
#   while still specifying a data_file.
set -euo pipefail
cd "$(dirname "$0")/.."

NAME="$1"; DIMS="$2"; QUANT="$3"; MODEL="$4"
QMODEL="${5:-}"; DATA="${6:-data/documents.json}"
if [ -z "$QMODEL" ] || [ "$QMODEL" = "-" ]; then QMODEL="$MODEL"; fi
PY="${PYTHON:-.venv/bin/python}"

export MONGODB_COLLECTION="kb_${NAME}"
export ATLAS_VECTOR_INDEX="vidx_${NAME}"
export ATLAS_TEXT_INDEX="tidx_${NAME}"
export EMBED_DIMENSIONS="$DIMS"
export VECTOR_QUANTIZATION="$QUANT"
export VOYAGE_EMBED_MODEL="$MODEL"
export VOYAGE_QUERY_MODEL="$QMODEL"

echo "[$NAME] ingest -> ${MONGODB_COLLECTION} (dims=${DIMS} quant=${QUANT} model=${MODEL} query_model=${QMODEL} data=${DATA})"
"$PY" ingest.py --data "$DATA" --replace --reindex

echo "[$NAME] eval"
start=$(date +%s)
"$PY" eval.py --first-stage-k 50
echo "[$NAME] eval elapsed: $(( $(date +%s) - start ))s"
