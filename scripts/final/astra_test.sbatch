#!/bin/bash
# One-time test-set scoring of the pre-selected Astra edit and its controls.
set -euo pipefail
source $ROOT/Phil_final/scripts/final/env.sh
stage 0.8B
for n in $NAMES; do
  $PY -u -m phil.models.infer_batched --model Qwen/Qwen3.5-0.8B --weights $ROOT/astra_final/$n.safetensors --data-dir $ROOT/data_final --splits test:500 --tag astra_$n --out-dir $ROOT/preds_final --batch 16
done
echo ASTRA_TEST_DONE
