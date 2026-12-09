#!/bin/bash
# Evaluate merged models from LIST on the GPUs in GPUS (e.g. "0 1"); skips models already evaluated.
ROOT=/home/tione/notebook/rlvr_alloc
cd $ROOT; source .venv_pin/bin/activate
read -ra G <<< "${GPUS:?set GPUS}"
worker() {
  local idx=$1 gpu=${G[$1]} i=0
  while read -r m; do
    if [ $((i % ${#G[@]})) -eq $idx ] && [ ! -f diag/eval/$m.parquet ]; then
      CUDA_VISIBLE_DEVICES=$gpu python code/scripts/diag_eval.py --model diag/merged/$m --out diag/eval/$m.parquet \
        > diag/log_$m.txt 2>&1
      grep -h "greedy .*avg" diag/log_$m.txt >> diag/summary.txt
    fi
    i=$((i + 1))
  done < ${LIST:?set LIST}
}
echo "[$(date '+%F %T')] start $LIST on GPUs ${G[*]}"
for k in "${!G[@]}"; do worker $k & done
wait
echo "[$(date '+%F %T')] LIST DONE $LIST"
