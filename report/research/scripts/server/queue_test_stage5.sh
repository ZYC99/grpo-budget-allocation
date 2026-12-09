#!/bin/bash
# Stage-5 supplemental test-set evaluation (2026-11-21). GPUs 0-3 only.
# Keeps the primary 25-model batch in diag/test/ & diag/scores_test/ untouched;
# writes strictly to diag/test_stage5/ & diag/scores_test_stage5/.
# Usage:
#   GPUS=0,1,2,3 setsid nohup bash code/scripts/queue_test_stage5.sh > logs/queue_test_stage5.log 2>&1 < /dev/null &
set -uo pipefail
ROOT=${RLVR_ROOT:-/home/tione/notebook/rlvr_alloc}
cd "$ROOT" || exit 1
source .venv_pin/bin/activate || exit 1
GPUS=${GPUS:-0,1,2,3}
[[ $GPUS =~ ^[0-3](,[0-3])*$ ]] || { echo "GPUS must select from project GPUs 0-3" >&2; exit 1; }
IFS=, read -r -a GPU_IDS <<< "$GPUS"
GPU_COUNT=${#GPU_IDS[@]}
[ "$(printf '%s\n' "${GPU_IDS[@]}" | sort -u | wc -l)" -eq "$GPU_COUNT" ] || { echo "duplicate GPU IDs" >&2; exit 1; }

OUT=diag/test_stage5
SCORES=diag/scores_test_stage5
CSV=diag/scores_test_stage5.csv
mkdir -p "$OUT" "$SCORES" diag/logs_test_stage5 diag/lists
log() { echo "[$(date '+%F %T')] $*"; }

exec 9>diag/.test_stage5_queue.lock
flock -n 9 || { log "another stage5 test queue owns the lock; exiting"; exit 1; }

log "checking GPUs $GPUS"
ok=0
while [ $ok -lt 3 ]; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPUS" | sort -n | tail -1)
  if [ "${used:-99999}" -lt 2000 ]; then ok=$((ok + 1)); else ok=0; fi
  sleep 20
done

[ -f "$ROOT/data/test_all.parquet" ] || python code/scripts/diag_test_set.py || exit 1

LIST=diag/lists/test_stage5.txt
{
  for g in G12 G13 G0b256g4lr5cos; do
    for s in 0 1 2; do echo "${g}_s${s}_200"; done
  done
  for s in 0 1 2; do echo "G0lr5cos400tis_s${s}_400"; done
} > "$LIST"

while read -r m; do [ -d "diag/merged/$m" ] || log "NOT MERGED, will be skipped: $m"; done < "$LIST"

log "stage-5 test evaluation of $(wc -l < "$LIST") models on GPUs $GPUS"
for pass in 1 2; do
  k=0
  for gpu in "${GPU_IDS[@]}"; do
    (
      i=0
      while read -r m; do
        if [ $((i % GPU_COUNT)) -eq $k ] && [ ! -f "$OUT/$m.parquet" ] && [ -d "diag/merged/$m" ]; then
          log "start $m on GPU $gpu (pass $pass)"
          if CUDA_VISIBLE_DEVICES=$gpu python code/scripts/diag_eval.py --model "diag/merged/$m" --data "$ROOT/data/test_all.parquet" \
            --n 16 --out "$OUT/$m.parquet" > "diag/logs_test_stage5/$m.txt" 2>&1 < /dev/null; then
            log "done $m on GPU $gpu"
          else
            log "failed $m on GPU $gpu; see diag/logs_test_stage5/$m.txt"
          fi
        fi
        i=$((i + 1))
      done < "$LIST"
    ) &
    k=$((k + 1))
  done
  wait
done

missing=0
while read -r m; do [ -f "$OUT/$m.parquet" ] || { missing=$((missing + 1)); log "MISSING $OUT/$m.parquet"; }; done < "$LIST"
log "stage-5 test evaluation finished, $missing missing"

DIAG_EVAL=$OUT DIAG_DATA=data/test_all.parquet DIAG_SCORES=$SCORES DIAG_CSV=$CSV \
  flock diag/.rescore.lock python code/scripts/diag_rescore.py > logs/diag_rescore_test_stage5.log 2>&1 || { log "rescoring failed"; exit 1; }
log "rescored: $(ls "$SCORES"/*.parquet 2>/dev/null | wc -l) models in $SCORES"
if [ "$missing" -eq 0 ]; then log "STAGE5 TEST ALL DONE"; else log "STAGE5 TEST INCOMPLETE: $missing missing"; exit 1; fi
