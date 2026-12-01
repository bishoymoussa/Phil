#!/bin/bash
# One-time test of the dev-selected Astra edit, on test rows 500:1000 (never used before).
set -euo pipefail
source $ROOT/Phil_final/scripts/final/env.sh
stage 0.8B
A=$ROOT/astra2_final; R=$(cat $A/selected.txt)
V() { $PY -u -m phil.astra.v2 score --data-dir $ROOT/data_final --test-rows 500:1000 "$@"; }
V --out $A/test_base.json
V --weights $A/box/r$R.safetensors --out $A/test_astra_r$R.json
V --adapter $ROOT/ckpt_final/0.8b-lora --out $A/test_lora.json
echo TEST_DONE r$R
