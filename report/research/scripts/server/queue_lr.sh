#!/bin/bash
# Run experiments back to back on one GPU pair at a chosen learning rate. Usage:
#   GPUS=0,1 STEPS=200 bash code/scripts/queue_lr.sh G0:1:5e-6 G1:0:5e-6
# Each item is GROUP:SEED:LR; the run is named GROUPlrTAG_sSEED, where TAG is 5 for 5e-6 and 10 for 1e-5.
# SUFFIX (e.g. r1) is appended to the group tag; REWARD=r1 is passed on to run_exp.sh.
# Finished items are skipped, so the queue can be restarted.
set -uo pipefail
ROOT=/home/tione/notebook/rlvr_alloc
STEPS=${STEPS:-200}
export STEPS
done_at() { [ "$(cat $1/ckpt/latest_checkpointed_iteration.txt 2>/dev/null)" = "$STEPS" ]; }
tag() { python3 -c "print(round(float('$1')*1e6))"; }
for ITEM in "$@"; do
  IFS=: read -r GROUP SEED RATE <<< "$ITEM"
  EXP=${GROUP}lr$(tag $RATE)${SUFFIX:-}_s${SEED}; OUT=$ROOT/exps/$EXP
  done_at $OUT && { echo "skip $EXP"; continue; }
  echo "[$(date '+%F %T')] start $EXP on GPUs $GPUS"
  GROUP=$GROUP SEED=$SEED LR=$RATE EXP=$EXP bash $ROOT/code/run_exp.sh > /dev/null
  if done_at $OUT; then
    date '+%F %T' > $OUT/DONE
    echo "[$(date '+%F %T')] done  $EXP"
  else
    echo "[$(date '+%F %T')] FAIL  $EXP (see $OUT/train.log)"
  fi
done
