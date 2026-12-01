#!/bin/bash
#SBATCH --job-name=phil-sel
#SBATCH --partition=multigpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/galoaa.b/phillm/logs/selective_%j.out
#SBATCH --error=/scratch/galoaa.b/phillm/logs/selective_%j.err

set -euo pipefail
source /scratch/galoaa.b/phillm/Phil/scripts/explorer/common.sh
export PHIL_VENV="${PHIL_VENV:-/scratch/galoaa.b/egoexo360/env}"
activate_phil_venv
cd "$PHIL_CODE"

MODEL="${MODEL:-Qwen/Qwen3.5-2B}"
DATA="$PHIL_SCRATCH/data"
PRED="$PHIL_SCRATCH/preds"
LORA="${LORA:-$PHIL_SCRATCH/checkpoints/qwen35-2b-lora}"
OUT="$PHIL_SCRATCH/checkpoints/qwen35-2b-selective"
DLAB_LIMIT="${DLAB_LIMIT:-200}"
EVAL_LIMIT="${EVAL_LIMIT:-50}"

mkdir -p "$PRED" "$(dirname "$OUT")"

# Prefer journey-synced LoRA; else HF hub adapter id
if [[ ! -f "$LORA/adapter_config.json" ]]; then
  echo "WARN: local LoRA missing at $LORA; using HF bishoygaloaa/phillm-qwen3.5-2b-lora"
  LORA="bishoygaloaa/phillm-qwen3.5-2b-lora"
fi

DLAB_PRED="$PRED/lora_dlab.jsonl"
if [[ ! -f "$DLAB_PRED" ]]; then
  python -m phil.models.infer_vllm \
    --model "$MODEL" --adapter "$LORA" \
    --data "$DATA/dlab.jsonl" --out "$DLAB_PRED" \
    --backend hf --no-fewshot --limit "$DLAB_LIMIT" --max-tokens 96
fi

python -m phil.models.agent label-calls \
  --gold "$DATA/dlab.jsonl" --pred "$DLAB_PRED" --out "$DATA/labels_dlab.jsonl"
python -m phil.models.agent selective-sft \
  --gold "$DATA/dlab.jsonl" --labels "$DATA/labels_dlab.jsonl" \
  --out "$DATA/selective_sft_dlab.jsonl"

python - <<'PY'
from pathlib import Path
import os
data = Path(os.environ.get("PHIL_SCRATCH", "/scratch/galoaa.b/phillm")) / "data"
rows = (data / "selective_sft_dlab.jsonl").read_text().splitlines()
n = len(rows)
n_dev = max(20, n // 10)
(data / "selective_sft_dev.jsonl").write_text("\n".join(rows[:n_dev]) + "\n")
(data / "selective_sft_train.jsonl").write_text("\n".join(rows[n_dev:]) + "\n")
print(f"selective train={n-n_dev} dev={n_dev}")
PY

python -m phil.models.train_lora \
  --model "$MODEL" \
  --train "$DATA/selective_sft_train.jsonl" \
  --dev "$DATA/selective_sft_dev.jsonl" \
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

echo "Selective adapter done: $OUT"

# Quick ID theta sweep
for theta in 0.05 0.1 0.2 0.35 0.5; do
  out="$PRED/selective_theta${theta}_test.jsonl"
  python -m phil.models.agent infer \
    --model "$MODEL" --adapter "$OUT" \
    --data "$DATA/test.jsonl" --out "$out" \
    --theta "$theta" --limit "$EVAL_LIMIT"
  python -m phil.eval.eval --gold "$DATA/test.jsonl" --pred "$out" \
    --out "${out%.jsonl}.metrics.json"
done

echo "Selective train+theta DONE"
