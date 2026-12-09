#!/bin/bash
# Round-2 diagnostics. GPUs 0,1: lr 5e-6 checkpoints once G1lr5_s0 ends. GPUs 2,3: once G10lr5_s1 ends,
# its checkpoint plus the round-2 (lr 1e-6) G1/G10 models. Then rescore everything with both scorers.
ROOT=/home/tione/notebook/rlvr_alloc
cd $ROOT; source .venv_pin/bin/activate
merge() { [ -d diag/merged/$1_$2 ] || CUDA_VISIBLE_DEVICES="" python code/scripts/diag_merge_one.py $1 $2 2>&1 | grep -v device_mesh; }
(
  while pgrep -f "[e]xperiment_name=G1lr5_s0 " > /dev/null; do sleep 60; done
  for r in G0lr5r1_s0 G0lr5_s1 G0lr5_s2; do merge $r 200; merge $r 100; done; merge G1lr5_s0 100
  printf "%s\n" G0lr5r1_s0_200 G0lr5_s1_200 G0lr5_s2_200 G0lr5r1_s0_100 G1lr5_s0_100 G0lr5_s1_100 G0lr5_s2_100 > diag/models_r2a.txt
  GPUS="0 1" LIST=diag/models_r2a.txt bash code/scripts/diag_evalq2.sh
) &
(
  while pgrep -f "[e]xperiment_name=G10lr5_s1 " > /dev/null; do sleep 60; done
  merge G10lr5_s1 200
  { echo G10lr5_s1_200; cat diag/models_rest.txt; } > diag/models_r2b.txt
  GPUS="2 3" LIST=diag/models_r2b.txt bash code/scripts/diag_evalq2.sh
) &
wait
python code/scripts/diag_rescore.py > logs/diag_rescore.log 2>&1
echo "[$(date '+%F %T')] ROUND2 DONE"
