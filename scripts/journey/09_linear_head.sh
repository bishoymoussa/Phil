#!/usr/bin/env bash
# Frozen-LLM + linear next-state head control (base; optional LoRA-frozen features).
# Uses GPU2 by default (avoid GPU4; probe-guided on 1, selective on 3).
set -euo pipefail
ROOT="${PHIL_ROOT:-/home/bi.ga/Phil}"
WORK="${PHIL_WORK:-/mnt/work/galoaa/phillm}"
PY="${PHIL_PY:-/home/bi.ga/.conda/envs/grpo-motion/bin/python}"
GPU="${CUDA_VISIBLE_DEVICES:-2}"
MODEL="${MODEL:-Qwen/Qwen3.5-2B}"
ADAPTER="${ADAPTER:-$WORK/checkpoints/qwen35-2b-lora}"
export PYTHONPATH="$ROOT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HOME="${HF_HOME:-$WORK/cache/hf}"
if [[ -f "$HOME/.cache/huggingface/token" ]]; then
  export HF_TOKEN
  HF_TOKEN=$(cat "$HOME/.cache/huggingface/token")
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi

mkdir -p "$WORK"/{logs,preds,probes,checkpoints}
LOG="$WORK/logs/linear_head.log"
echo "[linear_head] start $(date -Is) GPU=$GPU" | tee -a "$LOG"

# Base frozen LLM → linear head on cached hiddens (extract if needed)
CUDA_VISIBLE_DEVICES="$GPU" "$PY" -u -m phil.probing.linear_head \
  --work "$WORK" --model "$MODEL" --tag base \
  --train-limit "${TRAIN_LIMIT:-1000}" --eval-limit "${EVAL_LIMIT:-50}" \
  --layer -1 --alpha 1.0 \
  2>&1 | tee -a "$LOG"

# Optional: same head on LoRA-frozen backbone features
if [[ "${RUN_LORA_HEAD:-1}" == "1" && -f "$ADAPTER/adapter_config.json" ]]; then
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" -u -m phil.probing.linear_head \
    --work "$WORK" --model "$MODEL" --adapter "$ADAPTER" --tag lora \
    --train-limit "${TRAIN_LIMIT:-1000}" --eval-limit "${EVAL_LIMIT:-50}" \
    --layer -1 --alpha 1.0 \
    2>&1 | tee -a "$LOG"
fi

# Upload metrics to phillm-results if hub is available
"$PY" - <<'PY' 2>&1 | tee -a "$LOG" || true
import os
from pathlib import Path
try:
    from huggingface_hub import HfApi
except Exception as e:
    print("skip HF upload:", e)
    raise SystemExit(0)
work = Path(os.environ.get("PHIL_WORK", "/mnt/work/galoaa/phillm"))
preds = work / "preds"
files = sorted(preds.glob("linear_head_*.json")) + sorted(preds.glob("linear_head_*.jsonl"))
files = [f for f in files if f.is_file()]
if not files:
    print("no linear_head artifacts to upload")
    raise SystemExit(0)
token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
api = HfApi(token=token)
repo = "bishoygaloaa/phillm-results"
api.create_repo(repo_id=repo, repo_type="dataset", exist_ok=True)
for f in files:
    api.upload_file(
        path_or_fileobj=str(f),
        path_in_repo=f"preds/{f.name}",
        repo_id=repo,
        repo_type="dataset",
    )
    print("uploaded", f.name)
PY

echo "[linear_head] done $(date -Is)" | tee -a "$LOG"
