#!/bin/bash
# Evaluate the merged models on GPUs 0-3, decision-critical ones first. Skips models already evaluated.
ROOT=/home/tione/notebook/rlvr_alloc
cd $ROOT; source .venv_pin/bin/activate
LIST=${LIST:-diag/models_prio.txt}
worker() {
  local gpu=$1 i=0
  while read -r m; do
    if [ $((i % 4)) -eq $gpu ] && [ ! -f diag/eval/$m.parquet ]; then
      CUDA_VISIBLE_DEVICES=$gpu python code/scripts/diag_eval.py --model diag/merged/$m --out diag/eval/$m.parquet \
        > diag/log_$m.txt 2>&1
      tail -1 diag/log_$m.txt >> diag/summary.txt
    fi
    i=$((i + 1))
  done < $LIST
}
echo "[$(date '+%F %T')] start $LIST"
for g in 0 1 2 3; do worker $g & done
wait
echo "[$(date '+%F %T')] ALL DONE $(ls diag/eval/*.parquet | wc -l)"
