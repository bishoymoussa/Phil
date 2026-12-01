#!/usr/bin/env bash
# RQ3 selective caller: wait for LoRA dlab preds -> self-error labels ->
# selective SFT (init from LoRA) -> theta sweep + U_lambda -> HF push.
# Prefer GPU 3 (avoid GPU 4). Chains after lora_dlab if still running.
set -euo pipefail
ROOT=/home/bi.ga/Phil
WORK=/mnt/work/galoaa/phillm
PY=/home/bi.ga/.conda/envs/grpo-motion/bin/python
# nvidia-smi indices (PCI order). Prefer 3; avoid 4.
GPU="${CUDA_VISIBLE_DEVICES:-3}"
DLAB_LIMIT="${DLAB_LIMIT:-200}"
EVAL_LIMIT="${EVAL_LIMIT:-50}"
MODEL=Qwen/Qwen3.5-2B
LORA=$WORK/checkpoints/qwen35-2b-lora
OUT=$WORK/checkpoints/qwen35-2b-selective
HF_REPO=bishoygaloaa/phillm-qwen3.5-2b-selective

export PYTHONPATH=$ROOT
export HF_TOKEN=$(cat ~/.cache/huggingface/token)
export HUGGING_FACE_HUB_TOKEN=$HF_TOKEN
export HF_HOME=$WORK/cache/hf
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$WORK/logs" "$OUT" "$WORK/preds" "$WORK/data"

echo "[selective] waiting for LoRA adapter..."
while [[ ! -f $LORA/adapter_config.json ]]; do sleep 30; done

# Finish / ensure dlab preds (self-error labels need LoRA mistakes on dlab)
DLAB_PRED=$WORK/preds/lora_dlab.jsonl
if [[ ! -f $DLAB_PRED ]] || [[ $(wc -l < "$DLAB_PRED") -lt 50 ]]; then
  echo "[selective] running / completing dlab infer (limit=$DLAB_LIMIT) on GPU $GPU"
  # If another process owns the file, wait for it to finish first
  while pgrep -f "phil.models.infer_vllm.*dlab" >/dev/null 2>&1; do
    echo "[selective] waiting for existing dlab infer... $(wc -l < "$DLAB_PRED" 2>/dev/null || echo 0) lines"
    sleep 60
  done
  if [[ ! -f $DLAB_PRED ]] || [[ $(wc -l < "$DLAB_PRED") -lt 50 ]]; then
    export CUDA_VISIBLE_DEVICES=$GPU
    $PY -u -m phil.models.infer_vllm \
      --model "$MODEL" --adapter "$LORA" \
      --data "$WORK/data/dlab.jsonl" --out "$DLAB_PRED" \
      --backend hf --no-fewshot --limit "$DLAB_LIMIT" --max-tokens 96
  fi
else
  echo "[selective] using existing dlab preds: $(wc -l < "$DLAB_PRED") lines"
  while pgrep -f "phil.models.infer_vllm.*dlab" >/dev/null 2>&1; do
    echo "[selective] waiting for dlab infer to finish... $(wc -l < "$DLAB_PRED") lines"
    sleep 60
  done
fi

LABELS=$WORK/data/labels_dlab.jsonl
SFT_ALL=$WORK/data/selective_sft_dlab.jsonl
SFT_TRAIN=$WORK/data/selective_sft_train.jsonl
SFT_DEV=$WORK/data/selective_sft_dev.jsonl

echo "[selective] self-error labels + selective SFT data"
if [[ ! -f $LABELS ]] || [[ $(wc -l < "$LABELS") -lt 50 ]]; then
  $PY -m phil.models.agent label-calls \
    --gold "$WORK/data/dlab.jsonl" --pred "$DLAB_PRED" \
    --out "$LABELS"
fi
if [[ ! -f $SFT_ALL ]] || [[ $(wc -l < "$SFT_ALL") -lt 50 ]]; then
  $PY -m phil.models.agent selective-sft \
    --gold "$WORK/data/dlab.jsonl" --labels "$LABELS" \
    --out "$SFT_ALL"
fi

# Small held-out slice from selective data for eval_loss
export SFT_ALL SFT_TRAIN SFT_DEV
$PY - <<'PY'
from pathlib import Path
import os
rows = Path(os.environ["SFT_ALL"]).read_text().splitlines()
n = len(rows)
assert n >= 50, f"selective_sft too small: {n}"
n_dev = max(20, n // 10)
Path(os.environ["SFT_DEV"]).write_text("\n".join(rows[:n_dev]) + "\n")
Path(os.environ["SFT_TRAIN"]).write_text("\n".join(rows[n_dev:]) + "\n")
print(f"selective train={n-n_dev} dev={n_dev}")
PY

echo "[selective] train adapter init-from-LoRA on GPU $GPU"
export CUDA_VISIBLE_DEVICES=$GPU
$PY -u -m phil.models.train_lora \
  --model "$MODEL" \
  --train "$SFT_TRAIN" \
  --dev "$SFT_DEV" \
  --out "$OUT" \
  --from-messages \
  --init-adapter "$LORA" \
  --epochs 1.0 \
  --batch-size 1 \
  --grad-accum 8 \
  --lora-r 16 \
  --limit-train 2000 \
  --limit-dev 100 \
  --seed 42

echo "[selective] theta sweep + baselines n=$EVAL_LIMIT"
# LLM-only / always-call baselines if missing
if [[ ! -f $WORK/preds/llm_only_test.metrics.json ]]; then
  cp -f "$WORK/preds/lora_test.jsonl" "$WORK/preds/llm_only_test.jsonl" 2>/dev/null || true
  if [[ -f $WORK/preds/llm_only_test.jsonl ]]; then
    $PY -m phil.eval.eval --gold "$WORK/data/test.jsonl" --pred "$WORK/preds/llm_only_test.jsonl" \
      --out "$WORK/preds/llm_only_test.metrics.json"
  fi
fi
if [[ ! -f $WORK/preds/always_call_test.jsonl ]]; then
  $PY -u -m phil.models.agent infer \
    --model "$MODEL" --adapter "$OUT" \
    --data "$WORK/data/test.jsonl" --out "$WORK/preds/always_call_test.jsonl" \
    --force-call --limit "$EVAL_LIMIT" --max-tokens 96
  $PY -m phil.eval.eval --gold "$WORK/data/test.jsonl" --pred "$WORK/preds/always_call_test.jsonl" \
    --out "$WORK/preds/always_call_test.metrics.json"
fi

for theta in 0.05 0.1 0.2 0.35 0.5; do
  out=$WORK/preds/selective_theta${theta}_test.jsonl
  $PY -u -m phil.models.agent infer \
    --model "$MODEL" --adapter "$OUT" \
    --data "$WORK/data/test.jsonl" --out "$out" \
    --theta "$theta" --limit "$EVAL_LIMIT" --max-tokens 96
  $PY -m phil.eval.eval --gold "$WORK/data/test.jsonl" --pred "$out" \
    --out "${out%.jsonl}.metrics.json"
done

# Random caller matched to theta=0.2 call rate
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

echo "[selective] push HF $HF_REPO"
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

echo "[selective] DONE"
