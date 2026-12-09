#!/bin/bash
# Stage-6 queue (2026-11-27): G11 + 400 steps + TIM=k3tis (GPUs 0-3 only).
# Tests whether G11's information-guided allocation gain stacks on top of the stabilized 400-step k3tis baseline.
# Usage:
#   setsid nohup bash code/scripts/queue_1127.sh A > logs/queue_1127A.log 2>&1 < /dev/null &    # GPUs 0,1 (smoke + s0 + s2)
#   setsid nohup bash code/scripts/queue_1127.sh B > logs/queue_1127B.log 2>&1 < /dev/null &    # GPUs 2,3 (wait smoke + s1)
set -uo pipefail
ROOT=${ROOT:-/home/tione/notebook/rlvr_alloc}
cd "$ROOT"
if [ -f .venv_pin/bin/activate ]; then
  # shellcheck disable=SC1091
  source .venv_pin/bin/activate
fi
LANE=${1:?A or B}
case $LANE in
  A) GPUS=0,1 ;;
  B) GPUS=2,3 ;;
  *) echo "lane must be A or B" >&2; exit 1 ;;
esac
mkdir -p logs diag/lists diag/logs1127 diag/test_stage6 diag/scores_test_stage6 diag/logs_test_stage6 exps/_aborted

exec 9>"$ROOT/logs/.queue_1127_${LANE}.lock"
if ! flock -n 9; then
  echo "[$(date '+%F %T')] lane $LANE already running (lock held)" >&2
  exit 1
fi

log() { echo "[$(date '+%F %T')] $*"; }

wait_gpu() {
  local ok=0 used
  while [ $ok -lt 3 ]; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPUS" | sort -n | tail -1)
    if [ "${used:-99999}" -lt 2000 ]; then ok=$((ok + 1)); else ok=0; fi
    sleep 20
  done
}

merge() {
  local m=${1}_${2}
  [ -d "exps/$1/ckpt/global_step_$2" ] || { log "no checkpoint for $m"; return 1; }
  flock diag/.merge.lock bash -c "[ -s diag/merged/$m/model.safetensors ] || \
    CUDA_VISIBLE_DEVICES='' python code/scripts/diag_merge_one.py $1 $2 2>&1 | grep -v device_mesh"
  [ -s "diag/merged/$m/model.safetensors" ] || { log "merge failed for $m"; return 1; }
}

eval_one() {
  local tag=$1 m=$2 data=$3 out=$4 n=$5 logdir=$6 gpu
  gpu=${GPUS%%,*}
  [ -f "$out/$m.parquet" ] && { log "skip eval $out/$m.parquet"; return 0; }
  wait_gpu
  log "eval $tag $m (n=$n) on GPU $gpu"
  CUDA_VISIBLE_DEVICES=$gpu python code/scripts/diag_eval.py --model "diag/merged/$m" --data "$data" \
    --n "$n" --out "$out/$m.parquet" > "$logdir/${tag}_${m}.txt" 2>&1 < /dev/null
  if [ "$tag" = val ]; then
    grep -h "greedy .*avg" "$logdir/${tag}_${m}.txt" | sed "s/^/[s6] /" >> diag/summary.txt
  fi
  [ -f "$out/$m.parquet" ] || { log "FAIL eval $out/$m.parquet"; return 1; }
  log "done eval $out/$m.parquet"
}

rescore_val() {
  flock diag/.rescore.lock python code/scripts/diag_rescore.py > "logs/diag_rescore_1127${LANE}.log" 2>&1
  log "rescored val: $(($(wc -l < diag/scores_both.csv) - 1)) models"
}

rescore_test_s6() {
  DIAG_EVAL=diag/test_stage6 DIAG_DATA=data/test_all.parquet DIAG_SCORES=diag/scores_test_stage6 \
    DIAG_CSV=diag/scores_test_stage6.csv \
    flock diag/.rescore.lock python code/scripts/diag_rescore.py > "logs/diag_rescore_test_s6_${LANE}.log" 2>&1
  log "rescored test_stage6: $(ls diag/scores_test_stage6/*.parquet 2>/dev/null | wc -l) models"
}

done_at() { [ "$(cat "exps/$1/ckpt/latest_checkpointed_iteration.txt" 2>/dev/null)" = "${STEPS_TOTAL:-400}" ]; }

run_exp() {
  env -u LR -u SCHED -u REWARD -u BSZ -u ROLLOUT_N -u PILOT -u TIM -u SUFFIX -u PRIOR_A -u PRIOR_B -u RESUME -u VAL0 -u TEST_FREQ -u SAVE_FREQ \
    GPUS="$GPUS" "$@" bash code/run_exp.sh > /dev/null
}

smoke_g11tis() {
  local exp=smoke_G11tis line p
  [ -f "exps/$exp/SMOKE_OK" ] && { log "skip smoke $exp"; return 0; }
  wait_gpu
  [ -d "exps/$exp" ] && mv "exps/$exp" "exps/_aborted/${exp}_$(date +%m%d%H%M%S)"
  log "smoke $exp on GPUs $GPUS"
  run_exp GROUP=G11 LR=5e-6 SCHED=cos TIM=k3tis SEED=0 EXP="$exp" STEPS=3 VAL0=False TEST_FREQ=-1 SAVE_FREQ=-1
  line=$(grep -m1 "step:3 - " "exps/$exp/train.log" 2>/dev/null || true)
  [ -n "$line" ] || { log "SMOKE FAIL $exp: step 3 not reached"; return 1; }
  for p in "alloc/n_max:16" "alloc/n_min:4" "rollout_corr/rollout_is_mean:" "rollout_corr/rollout_rs_seq_mean_k3_masked_fraction:"; do
    echo "$line" | grep -q -- "$p" || { log "SMOKE FAIL $exp: '$p' not in step 3"; return 1; }
  done
  touch "exps/$exp/SMOKE_OK"
  log "SMOKE OK $exp"
}

train_and_eval() {
  local exp=$1 seed=$2 try
  if ! done_at "$exp"; then
    for try in 1 2; do
      wait_gpu
      [ -d "exps/$exp" ] && mv "exps/$exp" "exps/_aborted/${exp}_$(date +%m%d%H%M%S)"
      log "start $exp on GPUs $GPUS (try $try)"
      run_exp GROUP=G11 LR=5e-6 SCHED=cos TIM=k3tis SEED="$seed" EXP="$exp" STEPS=400 SAVE_FREQ=400
      if done_at "$exp"; then
        date '+%F %T' > "exps/$exp/DONE"
        log "done  $exp"
        break
      fi
      log "FAIL  $exp (try $try, see exps/$exp/train.log)"
    done
  else
    log "skip $exp"
  fi
  done_at "$exp" || return 1
  merge "$exp" 400 || return 1
  eval_one val "${exp}_400" "$ROOT/data/val.parquet" diag/eval 32 diag/logs1127 && rescore_val
  eval_one test "${exp}_400" "$ROOT/data/test_all.parquet" diag/test_stage6 16 diag/logs_test_stage6 && rescore_test_s6
}

log "lane $LANE (GPUs $GPUS) starts (stage 6: G11 + 400 steps + k3tis)"
if [ "$LANE" = A ]; then
  if smoke_g11tis; then
    train_and_eval G11lr5cos400tis_s0 0
    train_and_eval G11lr5cos400tis_s2 2
  fi
else
  log "waiting for exps/smoke_G11tis/SMOKE_OK from lane A"
  waited=0
  while [ ! -f exps/smoke_G11tis/SMOKE_OK ] && [ $waited -lt 1800 ]; do
    sleep 15
    waited=$((waited + 15))
  done
  if [ -f exps/smoke_G11tis/SMOKE_OK ]; then
    train_and_eval G11lr5cos400tis_s1 1
  else
    log "SMOKE_OK did not appear within 30m; lane B aborting"
    exit 1
  fi
fi
log "LANE $LANE (stage 6) ALL DONE"
