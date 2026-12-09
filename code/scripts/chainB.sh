#!/bin/bash
# GPUs 2,3: after G0lr5_s2, run R1 (corrected reward) for G0 at lr 5e-6, then G10 seed 1 at lr 5e-6 (strict).
cd /home/tione/notebook/rlvr_alloc
while pgrep -f "[e]xperiment_name=G0lr5_s2 " > /dev/null; do sleep 60; done
REWARD=r1 SUFFIX=r1 GPUS=2,3 STEPS=200 bash code/scripts/queue_lr.sh G0:0:5e-6
GPUS=2,3 STEPS=200 bash code/scripts/queue_lr.sh G10:1:5e-6
