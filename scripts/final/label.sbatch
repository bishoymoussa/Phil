#!/bin/bash
set -euo pipefail
source $ROOT/Phil_final/scripts/final/env.sh
stage 2B
$PY -u -m phil.models.infer_batched --model Qwen/Qwen3.5-2B --adapter $ROOT/ckpt_final/2b-lora --data-dir $ROOT/data_final --splits dlab:2000 --tag label_2B --out-dir $ROOT/preds_final --batch 32
$PY -m phil.models.sim_agent sft --gold $ROOT/data_final/dlab.jsonl --pred $ROOT/preds_final/label_2B__dlab.jsonl --out-dir $ROOT/sim_sft
