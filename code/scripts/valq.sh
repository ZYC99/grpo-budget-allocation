#!/bin/bash
# After the priority diagnostics, run the training-time validation on two frozen models.
cd /home/tione/notebook/rlvr_alloc
while ! grep -q "ALL DONE" logs/diag_evalq.log; do sleep 30; done
GROUP=G0 SEED=0 GPUS=0,1 EXP=G0_s0_200 MODEL=$PWD/diag/merged/G0_s0_200 bash code/run_val.sh > /dev/null 2>&1 &
GROUP=G0 SEED=0 GPUS=2,3 EXP=base MODEL=$PWD/models/Qwen2.5-Math-1.5B bash code/run_val.sh > /dev/null 2>&1 &
wait
echo "[$(date '+%F %T')] VALONLY DONE"
