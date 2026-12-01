#!/usr/bin/env bash
# Advance remaining midterm-critical runs while probe-guided / selective train:
# - finish LoRA probe controls if extract done
# - always-call baseline if missing
# - size-sweep zeroshot stubs (0.8B / 4B) on free GPU
# Avoid GPU 4.
set -euo pipefail
ROOT=/home/bi.ga/Phil
WORK=/mnt/work/galoaa/phillm
PY=/home/bi.ga/.conda/envs/grpo-motion/bin/python
GPU="${CUDA_VISIBLE_DEVICES:-3}"
MODEL_MAIN=Qwen/Qwen3.5-2B
LORA=$WORK/checkpoints/qwen35-2b-lora

export PYTHONPATH=$ROOT
export HF_TOKEN=$(cat ~/.cache/huggingface/token)
export HUGGING_FACE_HUB_TOKEN=$HF_TOKEN
export HF_HOME=$WORK/cache/hf
mkdir -p "$WORK/logs" "$WORK/preds"

echo "[advance] LoRA probe fit/controls if hidden ready"
if [[ -f $WORK/probes/lora/hidden_last_prompt.npz ]]; then
  if [[ ! -f $WORK/probes/lora/probe_results.json ]]; then
    while pgrep -f "phil.probing.probes.*probes/lora" >/dev/null 2>&1; do sleep 30; done
    if [[ ! -f $WORK/probes/lora/probe_results.json ]]; then
      $PY -m phil.probing.probes \
        --hidden $WORK/probes/lora/hidden_last_prompt.npz \
        --targets $WORK/probes/lora/targets.npz \
        --out $WORK/probes/lora/probe_results.json
    fi
  fi
  if [[ ! -f $WORK/probes/lora/controls.json ]]; then
    $PY -m phil.probing.controls \
      --hidden $WORK/probes/lora/hidden_last_prompt.npz \
      --targets $WORK/probes/lora/targets.npz \
      --out $WORK/probes/lora/controls.json || true
  fi
fi

echo "[advance] always-call baseline (n=50) if missing"
if [[ ! -f $WORK/preds/always_call_test.jsonl ]]; then
  export CUDA_VISIBLE_DEVICES=$GPU
  $PY -u -m phil.models.agent infer \
    --model $MODEL_MAIN --adapter $LORA \
    --data $WORK/data/test.jsonl --out $WORK/preds/always_call_test.jsonl \
    --force-call --limit 50
  $PY -m phil.eval.eval --gold $WORK/data/test.jsonl --pred $WORK/preds/always_call_test.jsonl \
    --out $WORK/preds/always_call_test.metrics.json
fi

echo "[advance] size-sweep zeroshot stubs (limit=30)"
export CUDA_VISIBLE_DEVICES=$GPU
for m in Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-4B; do
  tag=$(echo "$m" | tr '/.' '__')
  out=$WORK/preds/zeroshot_${tag}_test.jsonl
  if [[ -f $out ]]; then
    echo "skip existing $out"
    continue
  fi
  echo "[advance] zeroshot $m"
  $PY -u -m phil.models.infer_vllm \
    --model "$m" --data $WORK/data/test.jsonl --out "$out" \
    --backend hf --no-fewshot --limit 30 --max-tokens 96 || echo "WARN: $m failed"
  if [[ -f $out ]]; then
    $PY -m phil.eval.eval --gold $WORK/data/test.jsonl --pred "$out" \
      --out "${out%.jsonl}.metrics.json" || true
  fi
done

echo "[advance] DONE"
