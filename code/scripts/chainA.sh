#!/bin/bash
# Stage 2A on GPUs 0,1: after G0lr5_s1 finishes, run G1 and G10 at lr 5e-6 (strict reward, as all earlier runs).
cd /home/tione/notebook/rlvr_alloc
while pgrep -f "[e]xperiment_name=G0lr5_s1 " > /dev/null; do sleep 60; done
GPUS=0,1 STEPS=200 bash code/scripts/queue_lr.sh G1:0:5e-6 G10:0:5e-6
