#!/bin/bash
# One-off test-set evaluation (research/PLAN.md, 11 月 12 日 18:20). Optional arguments are lane PIDs to wait for:
#   setsid nohup bash code/scripts/queue_test.sh 2642492 2642493 > logs/queue_test.log 2>&1 < /dev/null &
# To use the already-free second pair, after retiring the old waiting launcher:
#   GPUS=2,3 setsid nohup bash code/scripts/queue_test.sh > logs/queue_test_1114.log 2>&1 < /dev/null &
# Evaluates the fixed list of step-200 models once on data/test_all.parquet (MATH500, AIME24, AIME25, AMC23):
# two greedy passes and 16 samples at T=1 per problem, one model per selected GPU, then both scorers.
# A model that already has a result is never evaluated again. Nothing is ever killed.
set -uo pipefail
ROOT=${RLVR_ROOT:-/home/tione/notebook/rlvr_alloc}
cd "$ROOT" || exit 1
source .venv_pin/bin/activate || exit 1
GPUS=${GPUS:-0,1,2,3}
[[ $GPUS =~ ^[0-3](,[0-3])*$ ]] || { echo "GPUS must select from project GPUs 0-3" >&2; exit 1; }
IFS=, read -r -a GPU_IDS <<< "$GPUS"
GPU_COUNT=${#GPU_IDS[@]}
[ "$(printf '%s\n' "${GPU_IDS[@]}" | sort -u | wc -l)" -eq "$GPU_COUNT" ] || { echo "duplicate GPU IDs" >&2; exit 1; }
OUT=diag/test
mkdir -p $OUT diag/logs_test diag/lists
log() { echo "[$(date '+%F %T')] $*"; }
exec 9>diag/.test_queue.lock
flock -n 9 || { log "another test queue owns the lock; exiting"; exit 1; }

if [ "$#" -gt 0 ]; then log "waiting for queue_1112.sh (pids $*)"; fi
for pid in "$@"; do
  while grep -qa "queue_1112.sh" /proc/$pid/cmdline 2>/dev/null; do sleep 60; done
done
log "lane dependencies satisfied; checking GPUs $GPUS"
ok=0
while [ $ok -lt 3 ]; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPUS | sort -n | tail -1)
  if [ "${used:-99999}" -lt 2000 ]; then ok=$((ok + 1)); else ok=0; fi
  sleep 20
done

python code/scripts/diag_test_set.py || exit 1
LIST=diag/lists/test.txt
{
  echo base
  for g in G0lr5cos G1lr5cos G10lr5cos G0b256lr5cos G11lr5cos G0 G7 G11; do
    for s in 0 1 2; do echo ${g}_s${s}_200; done
  done
} > $LIST
while read -r m; do [ -d diag/merged/$m ] || log "NOT MERGED, will be skipped: $m"; done < $LIST

log "test evaluation of $(wc -l < $LIST) models on GPUs $GPUS"
for pass in 1 2; do
  k=0
  for gpu in "${GPU_IDS[@]}"; do
    (
      i=0
      while read -r m; do
        if [ $((i % GPU_COUNT)) -eq $k ] && [ ! -f $OUT/$m.parquet ] && [ -d diag/merged/$m ]; then
          log "start $m on GPU $gpu (pass $pass)"
          if CUDA_VISIBLE_DEVICES=$gpu python code/scripts/diag_eval.py --model diag/merged/$m --data $ROOT/data/test_all.parquet \
            --n 16 --out $OUT/$m.parquet > diag/logs_test/$m.txt 2>&1 < /dev/null; then
            log "done $m on GPU $gpu"
          else
            log "failed $m on GPU $gpu; see diag/logs_test/$m.txt"
          fi
        fi
        i=$((i + 1))
      done < $LIST
    ) &
    k=$((k + 1))
  done
  wait
done
missing=0
while read -r m; do [ -f $OUT/$m.parquet ] || { missing=$((missing + 1)); log "MISSING $OUT/$m.parquet"; }; done < $LIST
log "test evaluation finished, $missing missing"
DIAG_EVAL=$OUT DIAG_DATA=data/test_all.parquet DIAG_SCORES=diag/scores_test DIAG_CSV=diag/scores_test.csv \
  flock diag/.rescore.lock python code/scripts/diag_rescore.py > logs/diag_rescore_test.log 2>&1 || { log "rescoring failed"; exit 1; }
log "rescored: $(ls diag/scores_test/*.parquet 2>/dev/null | wc -l) models in diag/scores_test"
if [ "$missing" -eq 0 ]; then log "TEST ALL DONE"; else log "TEST INCOMPLETE: $missing missing"; exit 1; fi
