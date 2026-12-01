#!/bin/bash
# LoRA SFT for Qwen3.5 size sweep. Override via --export or sbatch CLI:
#   MODEL, OUT_NAME, BATCH, GACC, LIMIT_TRAIN, LIMIT_DEV, EPOCHS
# Request GPU type on the sbatch line, e.g.:
#   sbatch --gres=gpu:a100:1 train_lora_scale.sbatch
#   sbatch --gres=gpu:h200:1 --partition=multigpu train_lora_scale.sbatch
#SBATCH --job-name=phil-lora-sc
#SBATCH --partition=multigpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/galoaa.b/phillm/logs/lora_scale_%j.out
#SBATCH --error=/scratch/galoaa.b/phillm/logs/lora_scale_%j.err

set -euo pipefail
source /scratch/galoaa.b/phillm/Phil/scripts/explorer/common.sh
export PHIL_VENV="${PHIL_VENV:-/scratch/galoaa.b/phillm/venv}"
activate_phil_venv
cd "$PHIL_CODE"

MODEL="${MODEL:-Qwen/Qwen3.5-4B}"
OUT_NAME="${OUT_NAME:-qwen35-4b-lora}"
OUT="$PHIL_SCRATCH/checkpoints/${OUT_NAME}"
DATA="$PHIL_SCRATCH/data"
BATCH="${BATCH:-1}"
GACC="${GACC:-16}"
EPOCHS="${EPOCHS:-1.0}"
LIMIT_TRAIN="${LIMIT_TRAIN:-}"
LIMIT_DEV="${LIMIT_DEV:-200}"
LORA_R="${LORA_R:-16}"
LR="${LR:-2e-4}"

# Avoid Triton PTX failures on older GPUs (V100/sm_70)
export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}"
export TORCH_COMPILE_DISABLE="${TORCH_COMPILE_DISABLE:-1}"

echo "[lora-scale] host=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} MODEL=$MODEL OUT=$OUT"
nvidia-smi -L || true

EXTRA=()
if [[ -n "$LIMIT_TRAIN" ]]; then EXTRA+=(--limit-train "$LIMIT_TRAIN"); fi
if [[ -n "$LIMIT_DEV" ]]; then EXTRA+=(--limit-dev "$LIMIT_DEV"); fi

python -u -m phil.models.train_lora \
  --model "$MODEL" \
  --train "$DATA/train.jsonl" \
  --dev "$DATA/dev.jsonl" \
  --out "$OUT" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH" \
  --grad-accum "$GACC" \
  --lora-r "$LORA_R" \
  --lr "$LR" \
  --seed 42 \
  "${EXTRA[@]}"

echo "LoRA done: $OUT"
ls -la "$OUT" | head

# Push adapter to HF when mapping is known
case "$OUT_NAME" in
  qwen35-4b-lora) HF_REPO=bishoygaloaa/phillm-qwen3.5-4b-lora ;;
  qwen35-9b-lora) HF_REPO=bishoygaloaa/phillm-qwen3.5-9b-lora ;;
  qwen35-27b-lora) HF_REPO=bishoygaloaa/phillm-qwen3.5-27b-lora ;;
  *) HF_REPO="" ;;
esac
if [[ -n "$HF_REPO" && -f "$OUT/adapter_config.json" ]]; then
  echo "[lora-scale] pushing $OUT -> $HF_REPO"
  python - <<PY
from huggingface_hub import upload_folder
upload_folder(
    folder_path="$OUT",
    repo_id="$HF_REPO",
    repo_type="model",
    commit_message="LoRA adapter $OUT_NAME from Explorer",
)
print("uploaded $HF_REPO")
PY
fi
