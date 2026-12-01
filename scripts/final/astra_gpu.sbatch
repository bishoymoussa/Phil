#!/bin/bash
# STEP=prep | score (NAMES="base r1 ctl_random ...")
set -euo pipefail
source $ROOT/Phil_final/scripts/final/env.sh
if [[ $ROOT == /scratch/galoaa.b/* ]]; then stage 0.8B; fi
A=$ROOT/astra_final
if [ $STEP = prep ]; then $PY -u -m phil.astra.prep --data-dir $ROOT/data_final --out $A/prep; NAMES=base; fi
for n in $NAMES; do
  [ -f $A/$n.score.json ] || $PY -u -m phil.astra.score --prep $A/prep --data-dir $ROOT/data_final $([ $n != base ] && echo --weights $A/$n.safetensors) --out $A/$n.score.json
done
echo ASTRA_GPU_DONE
