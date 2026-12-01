#!/bin/bash
# Whole test set (2,000 problems). WHAT=size:<S> (base+LoRA) | sim
set -euo pipefail
source $ROOT/Phil_final/scripts/final/env.sh
export PHIL_MAXN=2000
case $WHAT in
  size:*) S=${WHAT#size:}; stage $S
    $PY -u -m phil.models.infer_batched --model Qwen/Qwen3.5-$S --adapter $ROOT/ckpt_final/${S,,}-lora --data-dir $ROOT/data_final --splits test:2000 --tag full_lora_$S --out-dir $ROOT/preds_final --batch ${EBATCH:-16}
    $PY -u -m phil.models.infer_batched --model Qwen/Qwen3.5-$S --data-dir $ROOT/data_final --splits test:2000 --tag full_base_$S --out-dir $ROOT/preds_final --batch ${EBATCH:-16};;
  sim) stage 2B
    for k in selective:choose always:force; do
      $PY -u -m phil.models.sim_agent infer --model Qwen/Qwen3.5-2B --adapter $ROOT/ckpt_final/2b-sim2-${k%%:*} --data-dir $ROOT/data_final --out-dir $ROOT/preds_final --batch 32 --mode ${k##*:} --splits test:2000 --tag full_sim2_${k%%:*}
    done;;
esac
echo FULL_DONE $WHAT
