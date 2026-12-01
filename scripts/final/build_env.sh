#!/usr/bin/env bash
# Build a fresh PhiLLM env + cache models. Usage: build_env.sh <root> (conda must be on PATH)
set -euo pipefail
ROOT=$1
export PIP_CACHE_DIR=$ROOT/.pipcache CONDA_PKGS_DIRS=$ROOT/.condapkgs HF_HOME=$ROOT/hf_final
mkdir -p $ROOT/home; export HOME=$ROOT/home UV_CACHE_DIR=$ROOT/.uvcache XDG_CACHE_HOME=$ROOT/home/.cache
export CONDA_REPORT_ERRORS=false CONDA_NO_PLUGINS=true
unset PYTHONPATH PYTHONHOME || true
export PYTHONNOUSERSITE=1
if [ ! -x $ROOT/env_final/bin/python ]; then conda create -y -q --override-channels -c conda-forge --solver classic -p $ROOT/env_final python=3.11 pip; fi
PY=$ROOT/env_final/bin/python
$PY -m pip install -q uv
$PY -m uv pip install --python $PY torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
$PY -m uv pip install --python $PY transformers==5.20.2 peft==0.13.2 trl==1.14.2 accelerate==1.13.0 datasets==5.1.0 \
  huggingface_hub==2.4.0 tokenizers==0.23.3 safetensors==0.8.0 "numpy==1.26.3" scikit-learn==1.5.2 pytest pyyaml tqdm jsonlines scipy
$PY -c "import torch,transformers,peft,trl;print(torch.__version__,transformers.__version__,peft.__version__,trl.__version__)"
$PY - <<'P'
from huggingface_hub import snapshot_download
import os
for s in os.environ.get("SIZES","0.8B 2B 4B 9B").split(): print(snapshot_download(f"Qwen/Qwen3.5-{s}"))
P
$PY - <<P
from huggingface_hub import snapshot_download
snapshot_download("bishoygaloaa/phillm-data", repo_type="dataset", local_dir="$ROOT/data_final")
snapshot_download("bishoygaloaa/phillm-qwen3.5-2b-lora", local_dir="$ROOT/ckpt_final/2b-lora")
P
echo ENV_READY
