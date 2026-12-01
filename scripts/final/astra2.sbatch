#!/bin/bash
# STEP=prep | round N
set -uo pipefail
source $ROOT/Phil_final/scripts/final/env.sh
stage 0.8B
A=$ROOT/astra2_final; mkdir -p $A
mkdir -p $A/box
# Astra's code: read-only filesystem, no home or projects, no network, no environment, only $A/box writable
BOX="env -i bwrap --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs /home --tmpfs /projects --bind $A/box $A/box --unshare-net \
 --setenv PATH /usr/bin:/bin --setenv HOME $A/box --setenv TMPDIR $A/box --setenv PYTHONPATH $ROOT/Phil_final --setenv PHIL_STAGE $PHIL_STAGE --setenv HF_HOME $HF_HOME \
 --setenv HF_HUB_OFFLINE 1 --setenv TORCHDYNAMO_DISABLE 1 --setenv PYTHONNOUSERSITE 1 --setenv CUDA_VISIBLE_DEVICES ${CUDA_VISIBLE_DEVICES:-0}"
if [ "$STEP" = prep ]; then
  [ -f $A/problems.json ] || $PY -u -m phil.astra.v2 problems --data-dir $ROOT/data_final --out $A/problems.json
  [ -f $A/base.json ] || $PY -u -m phil.astra.v2 score --problems $A/problems.json --data-dir $ROOT/data_final --out $A/base.json
  $BOX bash -c 'ls -A /home /projects | head -3; touch /scratch/galoaa.b/x 2>&1 | head -1; cat /dev/null > /dev/tcp/1.1.1.1/443' 2>&1 | tail -3
  printf 'print(len(names()), run(TRAIN[:2])[0][:80]); t=trace(TRAIN[0], inputs_of=[list(names())[5]]); print(t["logits"].shape, len(t["hidden"]), {k:v.shape for k,v in t["inputs"].items()}); n=list(names())[5]; set_weight(n, get(n)*1.0001)\n' > $A/smoke.py
  $BOX $PY -u -m phil.astra.v2_kernel $A/problems.json $A/box/smoke.safetensors $A/smoke.py 2>&1 | tee $A/smoke.txt | grep -vE "transformers|Loading|^$" | tail -5
else
  timeout 1500 $BOX $PY -u -m phil.astra.v2_kernel $A/problems.json $A/box/r$N.safetensors $A/r$N.py > $A/r$N.kernel.full.txt 2>&1
  grep -vE "\[transformers\]|Loading weights|^$" $A/r$N.kernel.full.txt | tail -60 > $A/r$N.kernel.txt; tail -3 $A/r$N.kernel.txt
  [ -f $A/box/r$N.safetensors ] && $PY -u -m phil.astra.v2 score --problems $A/problems.json --data-dir $ROOT/data_final --weights $A/box/r$N.safetensors --out $A/r$N.json
fi
echo ASTRA2_DONE
