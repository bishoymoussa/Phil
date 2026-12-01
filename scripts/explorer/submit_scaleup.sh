#!/usr/bin/env bash
# Submit Qwen3.5 size-sweep zeroshot + LoRA on A100/H200 (multigpu).
# H100 lives on sharing (1h wall) — use only for short zeroshot if needed.
# Respect QoS: multigpu MaxJobs≈4 MaxSubmit≈8; gpu MaxTRES gres/gpu=1.
set -euo pipefail
CODE="${PHIL_CODE:-/scratch/galoaa.b/phillm/Phil}"
SCRATCH="${PHIL_SCRATCH:-/scratch/galoaa.b/phillm}"
cd "$CODE/scripts/explorer"
mkdir -p "$SCRATCH/logs" "$SCRATCH/checkpoints" "$SCRATCH/preds"

submit() {
  local label="$1"; shift
  local out
  if out=$(sbatch "$@" 2>&1); then
    echo "[ok] $label -> $out" >&2
    echo "$out" | awk '{print $NF}'
  else
    echo "[FAIL] $label -> $out" >&2
    return 1
  fi
}

echo "=== PhiLLM scale-up submit $(date -Is) ==="
echo "host=$(hostname) queue before:"
squeue -u "$USER" || true

# --- Zeroshot ID (n=50) on A100: 9B + 27B (0.8B/4B already have Journey metrics) ---
ZS9=$(submit zs9b --partition=multigpu --gres=gpu:a100:1 --job-name=phil-zs-9b \
  --export=ALL,MODEL=Qwen/Qwen3.5-9B,SPLIT=test,LIMIT=50,TAG=Qwen_Qwen3_5-9B \
  infer_adapter_eval.sbatch) || true

ZS27=$(submit zs27b --partition=multigpu --gres=gpu:h200:1 --job-name=phil-zs-27b \
  --export=ALL,MODEL=Qwen/Qwen3.5-27B,SPLIT=test,LIMIT=30,TAG=Qwen_Qwen3_5-27B \
  infer_adapter_eval.sbatch) || true

# --- Zeroshot OOD for 4B on A100 (ID already done on Journey) ---
for split in ood_mag ood_hor ood_obj ood_col; do
  submit "zs4b_$split" --partition=multigpu --gres=gpu:a100:1 --job-name=phil-zs4-$split \
    --export=ALL,MODEL=Qwen/Qwen3.5-4B,SPLIT=$split,LIMIT=30,TAG=Qwen_Qwen3_5-4B \
    infer_adapter_eval.sbatch || true
done

# --- LoRA 4B on A100 → then ID eval ---
LORA4=$(submit lora4b --partition=multigpu --gres=gpu:a100:1 --job-name=phil-lora-4b \
  --time=12:00:00 --mem=128G \
  --export=ALL,MODEL=Qwen/Qwen3.5-4B,OUT_NAME=qwen35-4b-lora,BATCH=1,GACC=16,LIMIT_TRAIN=4000,LIMIT_DEV=200 \
  train_lora_scale.sbatch) || true

if [[ -n "${LORA4:-}" ]]; then
  submit eval4b --dependency=afterok:"$LORA4" --partition=multigpu --gres=gpu:a100:1 \
    --job-name=phil-ev-4b \
    --export=ALL,MODEL=Qwen/Qwen3.5-4B,ADAPTER=$SCRATCH/checkpoints/qwen35-4b-lora,SPLIT=test,LIMIT=50,TAG=lora_qwen35_4b \
    infer_adapter_eval.sbatch || true
fi

# --- LoRA 9B on H200 → then ID eval ---
LORA9=$(submit lora9b --partition=multigpu --gres=gpu:h200:1 --job-name=phil-lora-9b \
  --time=16:00:00 --mem=256G \
  --export=ALL,MODEL=Qwen/Qwen3.5-9B,OUT_NAME=qwen35-9b-lora,BATCH=1,GACC=16,LIMIT_TRAIN=3000,LIMIT_DEV=150,LR=1e-4 \
  train_lora_scale.sbatch) || true

if [[ -n "${LORA9:-}" ]]; then
  submit eval9b --dependency=afterok:"$LORA9" --partition=multigpu --gres=gpu:h200:1 \
    --job-name=phil-ev-9b \
    --export=ALL,MODEL=Qwen/Qwen3.5-9B,ADAPTER=$SCRATCH/checkpoints/qwen35-9b-lora,SPLIT=test,LIMIT=50,TAG=lora_qwen35_9b \
    infer_adapter_eval.sbatch || true
fi

# --- LoRA 27B on H200 (shorter limit for overnight progress) ---
LORA27=$(submit lora27b --partition=multigpu --gres=gpu:h200:1 --job-name=phil-lora-27b \
  --time=20:00:00 --mem=256G \
  --export=ALL,MODEL=Qwen/Qwen3.5-27B,OUT_NAME=qwen35-27b-lora,BATCH=1,GACC=32,LIMIT_TRAIN=1500,LIMIT_DEV=100,LR=1e-4 \
  train_lora_scale.sbatch) || true

if [[ -n "${LORA27:-}" ]]; then
  submit eval27b --dependency=afterok:"$LORA27" --partition=multigpu --gres=gpu:h200:1 \
    --job-name=phil-ev-27b \
    --export=ALL,MODEL=Qwen/Qwen3.5-27B,ADAPTER=$SCRATCH/checkpoints/qwen35-27b-lora,SPLIT=test,LIMIT=30,TAG=lora_qwen35_27b \
    infer_adapter_eval.sbatch || true
fi

# Optional short H100 zeroshot 9B OOD mag if sharing slot free (1h wall)
submit zs9b_h100 --partition=sharing --gres=gpu:h100:1 --time=01:00:00 --job-name=phil-zs9-h100 \
  --export=ALL,MODEL=Qwen/Qwen3.5-9B,SPLIT=ood_mag,LIMIT=20,TAG=Qwen_Qwen3_5-9B \
  infer_adapter_eval.sbatch || true

echo "=== queue after ==="
squeue -u "$USER" -o "%.10i %.12P %.16j %.2t %.10M %R %b"
echo "LORA4=${LORA4:-} LORA9=${LORA9:-} LORA27=${LORA27:-} ZS9=${ZS9:-} ZS27=${ZS27:-}"
