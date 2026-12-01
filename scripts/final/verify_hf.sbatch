#!/bin/bash
# Reload adapters from a clean HF download; reproduce saved predictions on the first 20 test rows.
set -euo pipefail
source $ROOT/Phil_final/scripts/final/env.sh
stage 0.8B 4B
for s in 0.8B 4B; do
  $PY -u -m phil.models.infer_batched --model Qwen/Qwen3.5-$s --adapter $ROOT/hf_verify/${s,,} --data-dir $ROOT/data_final --splits test:20 --tag v_$s --out-dir $ROOT/verify_final --batch 16
  $PY - <<P
import json
a=[json.loads(l) for l in open("$ROOT/verify_final/v_${s}__test.jsonl")]
b={r["id"]:r for r in map(json.loads,open("$ROOT/preds_final/lora_${s}__test.jsonl"))}
print("VERIFY $s", sum(r["raw_output"]==b[r["id"]]["raw_output"] for r in a), "of", len(a))
P
done
