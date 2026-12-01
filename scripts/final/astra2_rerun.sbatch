#!/bin/bash
# Rerun Astra's exact blocks for rounds lost to harness bugs (r1 r2 r6), and score r4 (edit already made).
set -uo pipefail
source $ROOT/Phil_final/scripts/final/env.sh
stage 0.8B
A=$ROOT/astra2_final
BOX="env -i bwrap --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs /home --tmpfs /projects --bind $A/box $A/box --unshare-net \
 --setenv PATH /usr/bin:/bin --setenv HOME $A/box --setenv TMPDIR $A/box --setenv PYTHONPATH $ROOT/Phil_final --setenv PHIL_STAGE $PHIL_STAGE --setenv HF_HOME $HF_HOME \
 --setenv HF_HUB_OFFLINE 1 --setenv TORCHDYNAMO_DISABLE 1 --setenv PYTHONNOUSERSITE 1 --setenv CUDA_VISIBLE_DEVICES ${CUDA_VISIBLE_DEVICES:-0}"
for N in 1 2 4 6; do
  if [ $N != 4 ]; then
    [ -f $A/r$N.kernel_lost.txt ] || cp $A/r$N.kernel.txt $A/r$N.kernel_lost.txt
    timeout 1300 $BOX $PY -u -m phil.astra.v2_kernel $A/problems.json $A/box/r$N.safetensors $A/r$N.py > $A/r$N.kernel.full.txt 2>&1
    tr '\r' '\n' < $A/r$N.kernel.full.txt | grep -vE "\[transformers\]|Loading weights|^$" | tail -60 > $A/r$N.kernel.txt; echo "== r$N"; tail -3 $A/r$N.kernel.txt
  fi
  [ -f $A/box/r$N.safetensors ] && $PY -u -m phil.astra.v2 score --problems $A/problems.json --data-dir $ROOT/data_final --weights $A/box/r$N.safetensors --out $A/r$N.json 2>&1 | grep -E "SCORE_DONE|Error"
done
echo RERUN_DONE
