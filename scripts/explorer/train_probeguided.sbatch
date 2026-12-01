#!/bin/bash
#SBATCH --job-name=phil-pg
#SBATCH --partition=multigpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/galoaa.b/phillm/logs/probeguided_%j.out
#SBATCH --error=/scratch/galoaa.b/phillm/logs/probeguided_%j.err

set -euo pipefail
source /scratch/galoaa.b/phillm/Phil/scripts/explorer/common.sh
export PHIL_VENV="${PHIL_VENV:-/scratch/galoaa.b/egoexo360/env}"
activate_phil_venv
cd "$PHIL_CODE"

MODEL="${MODEL:-Qwen/Qwen3.5-2B}"
OUT="$PHIL_SCRATCH/checkpoints/qwen35-2b-probeguided"
EVAL_LIMIT="${EVAL_LIMIT:-50}"

python -m phil.models.train_probeguided \
  --model "$MODEL" \
  --train "$PHIL_SCRATCH/data/train.jsonl" \
  --dev "$PHIL_SCRATCH/data/dev.jsonl" \
  --out "$OUT" \
  --epochs 1 \
  --limit "${LIMIT:-3000}" \
  --aux-weight 0.1 \
  --seed 42

echo "Probe-guided train done: $OUT"
# ID eval
python -m phil.models.infer_vllm \
  --model "$MODEL" --adapter "$OUT" \
  --data "$PHIL_SCRATCH/data/test.jsonl" \
  --out "$PHIL_SCRATCH/preds/probeguided_test.jsonl" \
  --backend hf --no-fewshot --limit "$EVAL_LIMIT" --max-tokens 96
python -m phil.eval.eval \
  --gold "$PHIL_SCRATCH/data/test.jsonl" \
  --pred "$PHIL_SCRATCH/preds/probeguided_test.jsonl" \
  --out "$PHIL_SCRATCH/preds/probeguided_test.metrics.json"
echo "Probe-guided eval done"
