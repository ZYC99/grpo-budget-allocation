#!/bin/bash
# Run experiments back to back on one GPU pair. Usage:
#   GPUS=0,1 STEPS=200 bash scripts/queue.sh G3:0 G0:1 G3:1
# Each item is GROUP:SEED. An item counts as done when its checkpoint reached STEPS; done items are
# skipped, so the queue can be restarted after a crash. If the item is already running (e.g. started
# by an earlier queue), wait for it instead of starting a second copy.
set -uo pipefail
ROOT=/home/tione/notebook/rlvr_alloc
STEPS=${STEPS:-200}
export STEPS
done_at() { [ "$(cat $1/ckpt/latest_checkpointed_iteration.txt 2>/dev/null)" = "$STEPS" ]; }
for ITEM in "$@"; do
  GROUP=${ITEM%:*}; SEED=${ITEM#*:}; EXP=${GROUP}_s${SEED}; OUT=$ROOT/exps/$EXP
  done_at $OUT && { echo "skip $EXP"; continue; }
  if pgrep -f "[e]xperiment_name=$EXP " > /dev/null; then
    echo "[$(date '+%F %T')] wait  $EXP (already running)"
    while pgrep -f "[e]xperiment_name=$EXP " > /dev/null; do sleep 60; done
  else
    echo "[$(date '+%F %T')] start $EXP on GPUs $GPUS"
    GROUP=$GROUP SEED=$SEED bash $ROOT/code/run_exp.sh > /dev/null
  fi
  if done_at $OUT; then
    date '+%F %T' > $OUT/DONE
    echo "[$(date '+%F %T')] done  $EXP"
  else
    echo "[$(date '+%F %T')] FAIL  $EXP (see $OUT/train.log)"
  fi
done
