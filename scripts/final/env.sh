# source me: ROOT must be set
export HOME_REAL=$HOME HF_HOME=$ROOT/hf_final HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export HOME=$ROOT/home XDG_CACHE_HOME=$ROOT/home/.cache TRITON_CACHE_DIR=$ROOT/home/.triton
export TORCHDYNAMO_DISABLE=1 TORCH_COMPILE_DISABLE=1
unset PYTHONHOME; export PYTHONPATH=$ROOT/Phil_final
PY=$ROOT/env_final/bin/python
cd $ROOT/Phil_final
echo "[host] $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) job=$SLURM_JOB_ID git=$(git rev-parse --short HEAD)"
