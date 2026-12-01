#!/usr/bin/env bash
# Resume selective: theta-sweep + random baseline + HF push from existing adapter.
# Skips SFT. Prefer GPU 3. Avoid GPU 4.
set -euo pipefail
ROOT=/home/bi.ga/Phil
WORK=/mnt/work/galoaa/phillm
PY=/home/bi.ga/.conda/envs/grpo-motion/bin/python
GPU="${CUDA_VISIBLE_DEVICES:-3}"
EVAL_LIMIT="${EVAL_LIMIT:-50}"
MODEL=Qwen/Qwen3.5-2B
OUT=$WORK/checkpoints/qwen35-2b-selective
HF_REPO=bishoygaloaa/phillm-qwen3.5-2b-selective

export PYTHONPATH=$ROOT
export HF_TOKEN=$(cat ~/.cache/huggingface/token)
export HUGGING_FACE_HUB_TOKEN=$HF_TOKEN
export HF_HOME=$WORK/cache/hf
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$GPU
mkdir -p "$WORK/logs" "$WORK/preds"

[[ -f $OUT/adapter_config.json ]] || { echo "missing adapter $OUT"; exit 1; }
echo "[selective-theta] GPU=$GPU adapter=$OUT n=$EVAL_LIMIT"

# Prefer LoRA preds as LLM-only baseline if zeroshot-labelled llm_only is wrong/missing jsonl
if [[ ! -f $WORK/preds/llm_only_test.jsonl ]]; then
  if [[ -f $WORK/preds/lora_test.jsonl ]]; then
    cp -f "$WORK/preds/lora_test.jsonl" "$WORK/preds/llm_only_test.jsonl"
  elif [[ -f $WORK/preds/zeroshot_Qwen3_5_2B_test.jsonl ]]; then
    cp -f "$WORK/preds/zeroshot_Qwen3_5_2B_test.jsonl" "$WORK/preds/llm_only_test.jsonl"
  fi
fi
if [[ -f $WORK/preds/llm_only_test.jsonl ]] && [[ ! -f $WORK/preds/llm_only_test.metrics.json ]]; then
  $PY -m phil.eval.eval --gold "$WORK/data/test.jsonl" --pred "$WORK/preds/llm_only_test.jsonl" \
    --out "$WORK/preds/llm_only_test.metrics.json"
fi

# Drop incomplete always-call
if [[ -f $WORK/preds/always_call_test.jsonl ]] && [[ $(wc -l < "$WORK/preds/always_call_test.jsonl") -lt $EVAL_LIMIT ]]; then
  echo "[selective-theta] removing incomplete always_call ($(wc -l < "$WORK/preds/always_call_test.jsonl") lines)"
  rm -f "$WORK/preds/always_call_test.jsonl" "$WORK/preds/always_call_test.metrics.json"
fi

if [[ ! -f $WORK/preds/always_call_test.metrics.json ]]; then
  echo "[selective-theta] always-call baseline"
  $PY -u -m phil.models.agent infer \
    --model "$MODEL" --adapter "$OUT" \
    --data "$WORK/data/test.jsonl" --out "$WORK/preds/always_call_test.jsonl" \
    --force-call --limit "$EVAL_LIMIT" --max-tokens 96
  $PY -m phil.eval.eval --gold "$WORK/data/test.jsonl" --pred "$WORK/preds/always_call_test.jsonl" \
    --out "$WORK/preds/always_call_test.metrics.json"
fi

for theta in 0.05 0.1 0.2 0.35 0.5; do
  out=$WORK/preds/selective_theta${theta}_test.jsonl
  met=${out%.jsonl}.metrics.json
  if [[ -f $met ]]; then
    echo "[selective-theta] skip existing theta=$theta"
    continue
  fi
  if [[ -f $out ]] && [[ $(wc -l < "$out") -lt $EVAL_LIMIT ]]; then
    rm -f "$out"
  fi
  echo "[selective-theta] theta=$theta"
  $PY -u -m phil.models.agent infer \
    --model "$MODEL" --adapter "$OUT" \
    --data "$WORK/data/test.jsonl" --out "$out" \
    --theta "$theta" --limit "$EVAL_LIMIT" --max-tokens 96
  $PY -m phil.eval.eval --gold "$WORK/data/test.jsonl" --pred "$out" \
    --out "$met"
done

echo "[selective-theta] random caller baseline"
$PY - <<'PY'
import json
from pathlib import Path
from phil.eval.random_caller import run_random_baseline

pred = Path("/mnt/work/galoaa/phillm/preds")
mpath = pred / "selective_theta0.2_test.metrics.json"
call_rate = 0.3
if mpath.exists():
    call_rate = float(json.loads(mpath.read_text())["call_rate"])
run_random_baseline(
    "/mnt/work/galoaa/phillm/data/test.jsonl",
    str(pred / "llm_only_test.jsonl"),
    str(pred / "always_call_test.jsonl"),
    call_rate,
    str(pred / "random_caller"),
)
print("random baseline call_rate", call_rate)
PY

echo "[selective-theta] push HF $HF_REPO"
$PY - <<PY
from huggingface_hub import upload_folder
upload_folder(
    folder_path="$OUT",
    repo_id="$HF_REPO",
    repo_type="model",
    commit_message="Selective simulator-calling LoRA (self-error labels)",
)
print("uploaded $HF_REPO")
PY

echo "[selective-theta] DONE"
