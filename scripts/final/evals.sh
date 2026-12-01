#!/bin/bash
# evals.sh SIZE: base + LoRA on test:500 and OOD:200, then probe extraction. Skips finished pieces. ROOT/PY set by env.sh
set -euo pipefail
SIZE=$1; AD=$ROOT/ckpt_final/${SIZE,,}-lora; B=${EBATCH:-16}
SPL=${SPLITS:-test:500,ood_mag:200,ood_hor:200,ood_obj:200,ood_col:200}
PY=${PY:-$ROOT/env_final/bin/python}
$PY -u -m phil.models.infer_batched --model Qwen/Qwen3.5-$SIZE --data-dir $ROOT/data_final --splits $SPL --tag base_$SIZE --out-dir $ROOT/preds_final --batch $B
$PY -u -m phil.models.infer_batched --model Qwen/Qwen3.5-$SIZE --adapter $AD --data-dir $ROOT/data_final --splits $SPL --tag lora_$SIZE --out-dir $ROOT/preds_final --batch $B
if [ "${PROBE:-1}" = 1 ]; then
  for t in base lora; do
    D=$ROOT/probes_final/${t}_$SIZE; [ -f $D/probe.json ] && continue
    $PY -u -m phil.probing.final_probe extract --model Qwen/Qwen3.5-$SIZE $([ $t = lora ] && echo --adapter $AD) --data $ROOT/data_final/dev.jsonl --out $D
    $PY -m phil.probing.final_probe fit --dir $D
  done
fi
echo EVALS_DONE $SIZE
