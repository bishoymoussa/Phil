#!/usr/bin/env bash
# Shared Explorer env. Prefer existing venv (no conda).
set -euo pipefail

PHIL_SCRATCH="${PHIL_SCRATCH:-/scratch/galoaa.b/phillm}"
PHIL_CODE="${PHIL_CODE:-$PHIL_SCRATCH/Phil}"
export HF_HOME="${HF_HOME:-$PHIL_SCRATCH/hf_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export PYTHONPATH="$PHIL_CODE${PYTHONPATH:+:$PYTHONPATH}"
# Home quota is full — keep HF token on scratch only.
if [[ -z "${HF_TOKEN:-}" && -f "$HF_HOME/token" ]]; then
  export HF_TOKEN
  HF_TOKEN="$(cat "$HF_HOME/token")"
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi
# phillm venv is rooted on egoexo360; ensure conda libbz2 resolves.
export LD_LIBRARY_PATH="/scratch/galoaa.b/egoexo360/env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$HF_HOME" "$PHIL_SCRATCH"/{logs,checkpoints,preds,probes,weightspace}

# HF auth: home quota is often full — keep token under scratch HF_HOME (mode 600).
_hf_tok="${HF_TOKEN_FILE:-$HF_HOME/token}"
if [[ -z "${HF_TOKEN:-}" && -z "${HUGGING_FACE_HUB_TOKEN:-}" && -r "$_hf_tok" ]]; then
  export HF_TOKEN="$(<"$_hf_tok")"
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi
unset _hf_tok

# libbz2 for datasets/trl — compute images may miss soname libbz2.so.1.0
# Prefers scratch symlink tree (see /scratch/.../phillm/lib).
_libfix="$PHIL_SCRATCH/lib"
if [[ -d "$_libfix" ]]; then
  export LD_LIBRARY_PATH="${_libfix}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
for _bz in /scratch/galoaa.b/egoexo360/env/lib /usr/lib64 /lib64; do
  if [[ -e "$_bz/libbz2.so.1.0" || -e "$_bz/libbz2.so.1" ]]; then
    export LD_LIBRARY_PATH="${_bz}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    break
  fi
done
unset _bz _libfix

DEFAULT_VENV="/scratch/galoaa.b/phillm/venv"
FALLBACK_VENV="/scratch/galoaa.b/egoexo360/env"

activate_phil_venv() {
  local v="${PHIL_VENV:-$DEFAULT_VENV}"
  if [[ ! -x "$v/bin/python" ]]; then
    v="$FALLBACK_VENV"
  fi
  if [[ ! -x "$v/bin/python" ]]; then
    echo "ERROR: python not found in $v; run scripts/explorer/bootstrap_venv.sh" >&2
    exit 1
  fi
  if [[ -f "$v/bin/activate" ]]; then
    # shellcheck disable=SC1090
    source "$v/bin/activate"
  else
    export PATH="$v/bin:$PATH"
    export VIRTUAL_ENV="$v"
  fi
  hash -r
  echo "Using venv: $v"
  echo "python=$(command -v python) version=$(python -V 2>&1)"
  export PYTHONPATH="$PHIL_CODE${PYTHONPATH:+:$PYTHONPATH}"
  # Avoid pip editable installs on broken site-packages; rely on PYTHONPATH.
}
