#!/bin/bash
# Reproduce the midterm 2B LoRA on its 50 problems: 96-token cap as then, then 512; padded vs unpadded.
set -euo pipefail
source $ROOT/Phil_final/scripts/final/env.sh
if [[ $ROOT == /scratch/galoaa.b/* ]]; then stage 2B; fi
R() { $PY -u -m phil.models.infer_batched --model Qwen/Qwen3.5-2B --adapter $ROOT/ckpt_final/2b-lora --data-dir $ROOT/data_final --splits test:50 --out-dir $ROOT/gate_final "$@"; }
R --tag nopad96 --max-new 96 --no-pad
R --tag nopad512 --no-pad
R --tag pad512
$PY -m pytest -q tests 2>&1 | tail -3
