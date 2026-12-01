#!/bin/bash
set -euo pipefail
source $ROOT/Phil_final/scripts/final/env.sh
if [[ $ROOT == /scratch/galoaa.b/* ]]; then stage $SIZE; fi
bash scripts/final/evals.sh $SIZE
