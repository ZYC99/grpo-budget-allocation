#!/bin/bash
# Stage-6B queue (2026-11-27): H3 Estimator-Matching Control under Dr.GRPO (GPUs 4-7).
# Compares G0 (uniform) vs G11 (fisher allocation) with algorithm.norm_adv_by_std_in_grpo=False (Dr.GRPO),
# lr=1e-6, 200 steps, 3 seeds each -> matches G0/G11/G12/G13 under GRPO-std.
# Usage:
#   setsid nohup bash code/scripts/queue_1127_h3.sh C > logs/queue_1127C.log 2>&1 < /dev/null &   # GPUs 4,5 (G0dr)
#   setsid nohup bash code/scripts/queue_1127_h3.sh D > logs/queue_1127D.log 2>&1 < /dev/null &   # GPUs 6,7 (G11dr)
set -uo pipefail
ROOT=${ROOT:-/home/tione/notebook/rlvr_alloc}
cd "$ROOT"
if [ -f .venv_pin/bin/activate ]; then
  # shellcheck disable=SC1091
  source .venv_pin/bin/activate
fi
LANE=${1:?C or D}
case $LANE in
  C) GPUS=4,5 ;;
  D) GPUS=6,7 ;;
  *) echo "lane must be C or D" >&2; exit 1 ;;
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
    grep -h "greedy .*avg" "$logdir/${tag}_${m}.txt" | sed "s/^/[s6h3] /" >> diag/summary.txt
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

done_at() { [ "$(cat "exps/$1/ckpt/latest_checkpointed_iteration.txt" 2>/dev/null)" = "200" ]; }

run_dr_exp() {
  env -u LR -u SCHED -u REWARD -u BSZ -u ROLLOUT_N -u PILOT -u TIM -u SUFFIX -u PRIOR_A -u PRIOR_B -u RESUME -u VAL0 -u TEST_FREQ -u SAVE_FREQ \
    GPUS="$GPUS" "$@" bash code/run_exp.sh algorithm.norm_adv_by_std_in_grpo=False > /dev/null
}

smoke_dr() {
  local exp=smoke_$1 grp=$2 pats=$3 line p
  [ -f "exps/$exp/SMOKE_OK" ] && { log "skip smoke $exp"; return 0; }
  wait_gpu
  [ -d "exps/$exp" ] && mv "exps/$exp" "exps/_aborted/${exp}_$(date +%m%d%H%M%S)"
  log "smoke $exp on GPUs $GPUS"
  run_dr_exp GROUP="$grp" LR=1e-6 SEED=0 EXP="$exp" STEPS=3 VAL0=False TEST_FREQ=-1 SAVE_FREQ=-1
  grep -q "'norm_adv_by_std_in_grpo': False" "exps/$exp/train.log" || { log "SMOKE FAIL $exp: norm_adv_by_std_in_grpo not False"; return 1; }
  line=$(grep -m1 "step:3 - " "exps/$exp/train.log" 2>/dev/null || true)
  [ -n "$line" ] || { log "SMOKE FAIL $exp: step 3 not reached"; return 1; }
  for p in $pats; do
    echo "$line" | grep -q -- "$p" || { log "SMOKE FAIL $exp: '$p' not in step 3"; return 1; }
  done
  touch "exps/$exp/SMOKE_OK"
  log "SMOKE OK $exp"
}

train_and_eval() {
  local exp=$1 grp=$2 seed=$3 try
  if ! done_at "$exp"; then
    for try in 1 2; do
      wait_gpu
      [ -d "exps/$exp" ] && mv "exps/$exp" "exps/_aborted/${exp}_$(date +%m%d%H%M%S)"
      log "start $exp on GPUs $GPUS (try $try)"
      run_dr_exp GROUP="$grp" LR=1e-6 SEED="$seed" EXP="$exp" STEPS=200 SAVE_FREQ=200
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
  merge "$exp" 200 || return 1
  eval_one val "${exp}_200" "$ROOT/data/val.parquet" diag/eval 32 diag/logs1127 && rescore_val
  eval_one test "${exp}_200" "$ROOT/data/test_all.parquet" diag/test_stage6 16 diag/logs_test_stage6 && rescore_test_s6
}

log "lane $LANE (GPUs $GPUS) starts (stage 6B: Dr.GRPO H3 control)"
if [ "$LANE" = C ]; then
  if smoke_dr G0dr G0 "alloc/n_max:8 alloc/n_min:8"; then
    for s in 0 1 2; do train_and_eval "G0dr_s${s}" G0 "$s"; done
  fi
else
  if smoke_dr G11dr G11 "alloc/n_max:16 alloc/n_min:4"; then
    for s in 0 1 2; do train_and_eval "G11dr_s${s}" G11 "$s"; done
  fi
fi
log "LANE $LANE (stage 6B) ALL DONE"
