#!/bin/bash
# env: ROOT SIZE [BATCH=2 GACC=8 EXTRA=]. Same recipe for every size; resumes if checkpoints exist.
set -euo pipefail
source $ROOT/Phil_final/scripts/final/env.sh
if [[ $ROOT == /scratch/galoaa.b/* ]]; then stage $SIZE; fi
OUT=$ROOT/ckpt_final/${SIZE,,}-lora
if [ ! -f $OUT/train_metrics.json ]; then
  $PY -u -m phil.models.train_lora --model Qwen/Qwen3.5-$SIZE --train $ROOT/data_final/train.jsonl --dev $ROOT/data_final/dev.jsonl \
    --out $OUT --epochs 1 --lr 2e-4 --lora-r 16 --batch-size ${BATCH:-2} --grad-accum ${GACC:-8} --seed 42 \
    --limit-train 8000 --limit-dev 500 --save-steps 100 --resume ${EXTRA:-}
fi
echo TRAIN_DONE $SIZE
if [ "${THEN_EVAL:-0}" = 1 ]; then bash scripts/final/evals.sh $SIZE; fi
