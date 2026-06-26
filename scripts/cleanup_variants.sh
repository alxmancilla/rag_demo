#!/usr/bin/env bash
# Drop the per-variant collections (and their Atlas Search indexes) created by
# compare_variants.sh. Reads the same matrix from scripts/variants.sh.
#
# Usage: bash scripts/cleanup_variants.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/variants.sh

PY="${PYTHON:-.venv/bin/python}"
for v in "${VARIANTS[@]}"; do
  read -r name _ <<< "$v"
  MONGODB_COLLECTION="kb_${name}" "$PY" -c \
    'import config; c=config.get_collection(); c.drop(); print("dropped", c.full_name)'
done
