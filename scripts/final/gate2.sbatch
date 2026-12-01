#!/bin/bash
# Why does bf16 differ from the midterm (fp16)? Same 50 problems, fp16 and fp32.
set -euo pipefail
source $ROOT/Phil_final/scripts/final/env.sh
stage 2B
R() { PHIL_DTYPE=$1 $PY -u -m phil.models.infer_batched --model Qwen/Qwen3.5-2B --adapter $ROOT/ckpt_final/2b-lora --data-dir $ROOT/data_final --splits test:50 --out-dir $ROOT/gate_final "${@:2}"; }
R float16 --tag fp16_nopad96 --max-new 96 --no-pad
R float32 --tag fp32_nopad512 --no-pad
R float32 --tag fp32_pad512
