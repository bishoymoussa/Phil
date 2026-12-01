# source me: ROOT must be set
export HOME_REAL=$HOME HF_HOME=$ROOT/hf_final HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export HOME=$ROOT/home XDG_CACHE_HOME=$ROOT/home/.cache TRITON_CACHE_DIR=$ROOT/home/.triton
export TORCHDYNAMO_DISABLE=1 TORCH_COMPILE_DISABLE=1
unset PYTHONHOME; export PYTHONPATH=$ROOT/Phil_final
PY=$ROOT/env_final/bin/python
cd $ROOT/Phil_final
echo "[host] $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) job=$SLURM_JOB_ID git=$(git rev-parse --short HEAD)"

stage() {  # stage SIZE...: copy weights to node-local disk (sequential reads)
  export PHIL_STAGE=/tmp/phil_${SLURM_JOB_ID}; mkdir -p $PHIL_STAGE; trap 'rm -rf "$PHIL_STAGE"' EXIT
  for s in "$@"; do
    src=$(ls -d $ROOT/hf_final/hub/models--Qwen--Qwen3.5-$s/snapshots/*/ | head -1); mkdir -p $PHIL_STAGE/Qwen3.5-$s
    ls $src | xargs -P 8 -I{} dd if=$src/{} of=$PHIL_STAGE/Qwen3.5-$s/{} bs=16M status=none
  done
  echo "[stage] $(du -sh $PHIL_STAGE | cut -f1) in ${SECONDS}s"
}
