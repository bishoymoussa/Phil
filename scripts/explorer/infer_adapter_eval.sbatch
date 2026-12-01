#!/bin/bash
# Eval a LoRA/adapter on ID or OOD split. Env: MODEL, ADAPTER, SPLIT, LIMIT, TAG
#SBATCH --job-name=phil-eval
#SBATCH --partition=multigpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/galoaa.b/phillm/logs/eval_%j.out
#SBATCH --error=/scratch/galoaa.b/phillm/logs/eval_%j.err

set -euo pipefail
source /scratch/galoaa.b/phillm/Phil/scripts/explorer/common.sh
export PHIL_VENV="${PHIL_VENV:-/scratch/galoaa.b/phillm/venv}"
activate_phil_venv
cd "$PHIL_CODE"

MODEL="${MODEL:-Qwen/Qwen3.5-4B}"
ADAPTER="${ADAPTER:-}"
SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-50}"
TAG="${TAG:-$(echo "$MODEL" | tr '/.' '__')}"
if [[ -n "$ADAPTER" ]]; then
  OUT="$PHIL_SCRATCH/preds/${TAG}_${SPLIT}.jsonl"
else
  OUT="$PHIL_SCRATCH/preds/zeroshot_${TAG}_${SPLIT}.jsonl"
fi
DATA="$PHIL_SCRATCH/data/${SPLIT}.jsonl"

echo "[eval] MODEL=$MODEL ADAPTER=$ADAPTER SPLIT=$SPLIT OUT=$OUT"
nvidia-smi -L || true

EXTRA=(--backend hf --no-fewshot --limit "$LIMIT" --max-tokens 96)
if [[ -n "$ADAPTER" ]]; then EXTRA+=(--adapter "$ADAPTER"); fi

python -u -m phil.models.infer_vllm \
  --model "$MODEL" \
  --data "$DATA" \
  --out "$OUT" \
  "${EXTRA[@]}"

python -m phil.eval.eval --gold "$DATA" --pred "$OUT" --out "${OUT%.jsonl}.metrics.json"
echo "done $OUT"
cat "${OUT%.jsonl}.metrics.json"
