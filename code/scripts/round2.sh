#!/bin/bash
# After process PID ends, smoke-test some groups for 3 steps on this GPU pair; run the queue only if all pass.
# Usage: GPUS=0,1 bash scripts/round2.sh PID "G7 G9" G7:0 G9:0 ...
set -uo pipefail
ROOT=/home/tione/notebook/rlvr_alloc
PID=$1; SMOKE=$2; shift 2
tail --pid=$PID -f /dev/null
for GROUP in $SMOKE; do
  OUT=$ROOT/exps/smoke_$GROUP
  rm -rf $OUT
  echo "[$(date '+%F %T')] smoke $GROUP on GPUs $GPUS"
  GROUP=$GROUP EXP=smoke_$GROUP STEPS=3 VAL0=False TEST_FREQ=-1 SAVE_FREQ=-1 bash $ROOT/code/run_exp.sh > /dev/null
  grep -q "step:3 - " $OUT/train.log || { echo "[$(date '+%F %T')] SMOKE FAIL $GROUP: queue not started"; exit 1; }
done
echo "[$(date '+%F %T')] SMOKE OK $SMOKE"
exec bash $ROOT/code/scripts/queue.sh "$@"
