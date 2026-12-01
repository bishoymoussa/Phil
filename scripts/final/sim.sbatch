#!/bin/bash
# KIND=selective|always. Continue-train from the 2B LoRA, gate on dev, then evaluate.
set -euo pipefail
source $ROOT/Phil_final/scripts/final/env.sh
stage 2B
OUT=$ROOT/ckpt_final/2b-sim-$KIND
[ -f $OUT/train_metrics.json ] || $PY -u -m phil.models.train_lora --model Qwen/Qwen3.5-2B --train $ROOT/sim_sft/${KIND}_train.jsonl --dev $ROOT/sim_sft/${KIND}_dev.jsonl \
  --from-messages --init-adapter $ROOT/ckpt_final/2b-lora --out $OUT --epochs 3 --lr 1e-4 --batch-size 2 --grad-accum 8 --max-seq-len 1536 --seed 42 --save-steps 40 --resume
I() { $PY -u -m phil.models.sim_agent infer --model Qwen/Qwen3.5-2B --adapter $OUT --data-dir $ROOT/data_final --out-dir $ROOT/preds_final --batch 32 "$@"; }
M=choose; [ $KIND = always ] && M=force
I --mode $M --splits dev:200 --tag sim_${KIND}
I --mode $M --splits test:500,ood_mag:200 --tag sim_${KIND}
echo SIM_DONE $KIND
