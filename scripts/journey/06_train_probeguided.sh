#!/usr/bin/env bash
# Probe-guided LoRA train -> ID (+OOD) eval -> HF push.
# Prefer GPU 1 or 3 on Journey V100s (avoid GPU 4 CUDA kernel issues).
set -euo pipefail
ROOT=/home/bi.ga/Phil
WORK=/mnt/work/galoaa/phillm
PY=/home/bi.ga/.conda/envs/grpo-motion/bin/python
# nvidia-smi indices (PCI order). Prefer 1 or 3; avoid 4 (CUDA kernel image issues).
GPU="${CUDA_VISIBLE_DEVICES:-1}"
LIMIT="${LIMIT:-3000}"
EVAL_LIMIT="${EVAL_LIMIT:-50}"
MODEL=Qwen/Qwen3.5-2B
OUT=$WORK/checkpoints/qwen35-2b-probeguided
HF_REPO=bishoygaloaa/phillm-qwen3.5-2b-probeguided

export PYTHONPATH=$ROOT
export HF_TOKEN=$(cat ~/.cache/huggingface/token)
export HUGGING_FACE_HUB_TOKEN=$HF_TOKEN
export HF_HOME=$WORK/cache/hf
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$WORK/logs" "$OUT" "$WORK/preds"

INIT_ADAPTER="${INIT_ADAPTER:-$WORK/checkpoints/qwen35-2b-lora}"
AUX_WEIGHT="${AUX_WEIGHT:-0.05}"
LR="${LR:-1e-4}"
echo "[probeguided] GPU=$GPU (PCI_BUS_ID) limit=$LIMIT init=$INIT_ADAPTER aux=$AUX_WEIGHT lr=$LR -> $OUT"
export CUDA_VISIBLE_DEVICES=$GPU
# Move aside collapsed checkpoint if present
if [[ -f "$OUT/adapter_model.safetensors" ]] && [[ "${FORCE_RETRAIN:-1}" == "1" ]]; then
  ts=$(date +%Y%m%d_%H%M%S)
  mv "$OUT" "${OUT}.collapsed_${ts}" || true
  mkdir -p "$OUT"
fi
$PY -u -m phil.models.train_probeguided \
  --model "$MODEL" \
  --train "$WORK/data/train.jsonl" \
  --dev "$WORK/data/dev.jsonl" \
  --out "$OUT" \
  --epochs 1 \
  --limit "$LIMIT" \
  --aux-weight "$AUX_WEIGHT" \
  --lr "$LR" \
  --init-adapter "$INIT_ADAPTER" \
  --seed 42

echo "[probeguided] eval ID + OOD (n=$EVAL_LIMIT)"
for split in test ood_mag ood_hor ood_obj ood_col; do
  out=$WORK/preds/probeguided_${split}.jsonl
  $PY -u -m phil.models.infer_vllm \
    --model "$MODEL" --adapter "$OUT" \
    --data "$WORK/data/${split}.jsonl" --out "$out" \
    --backend hf --no-fewshot --limit "$EVAL_LIMIT" --max-tokens 96
  $PY -m phil.eval.eval \
    --gold "$WORK/data/${split}.jsonl" --pred "$out" \
    --out "${out%.jsonl}.metrics.json"
done

echo "[probeguided] push HF $HF_REPO"
$PY - <<PY
from huggingface_hub import upload_folder
upload_folder(
    folder_path="$OUT",
    repo_id="$HF_REPO",
    repo_type="model",
    commit_message="Probe-guided LoRA adapter (aux heads + SFT)",
)
print("uploaded $HF_REPO")
PY

echo "[probeguided] DONE"
