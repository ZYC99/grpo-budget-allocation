#!/bin/bash
# Stage-6B lane 2 on Hygon DCU (tc-server), strictly locked to HCU 2,3.
# Disjoint set: G11dr_s1, G0dr_s2, G11dr_s2 (lane 1 on HCU 0,1 runs G0dr_s0, G11dr_s0, G0dr_s1).
# Keeps HCU 4,5 completely free and never touches HCU 6,7.
# Includes a background comgr-* temp cleaner so Hygon ROCm JIT compilation never fills /.
# Usage:
#   setsid nohup bash code/scripts/queue_hygon_h3_23.sh >> logs/queue_hygon_h3_23.log 2>&1 < /dev/null &
set -uo pipefail
ROOT=${ROOT:-/home/tione/notebook/rlvr_alloc}
cd "$ROOT"
if [ -f .venv_pin/bin/activate ]; then
  # shellcheck disable=SC1091
  source .venv_pin/bin/activate
fi
GPUS=2,3
mkdir -p logs diag/lists diag/logs_hygon_h3 diag/eval diag/scores diag/test_stage6 diag/scores_test_stage6 diag/logs_test_stage6 exps/_aborted
unset TMPDIR TEMP TMP RAY_TMPDIR

exec 9>"$ROOT/logs/.queue_hygon_h3_23.lock"
if ! flock -n 9; then
  echo "[$(date '+%F %T')] queue_hygon_h3_23 already running (lock held)" >&2
  exit 1
fi

log() { echo "[$(date '+%F %T')] $*"; }

# Periodic cleanup of leaked amd_comgr temp dirs (>10 min old) in /tmp and $ROOT/.tmp
(
  while true; do
    find /tmp "$ROOT/.tmp" -maxdepth 1 -name 'comgr-*' -mmin +10 -exec rm -rf {} + 2>/dev/null || true
    sleep 300
  done
) &
CLEANER_PID=$!
trap 'kill $CLEANER_PID 2>/dev/null || true' EXIT

wait_gpu() {
  local ok=0 used
  while [ $ok -lt 3 ]; do
    used=$(/opt/hyhal/bin/hy-smi --showmeminfo vram 2>/dev/null | awk '
      /HCU\[(2|3)\].*vram Total Used Memory/ {
        v = $NF + 0; if (v > m) m = v; seen++
      }
      END { print (seen >= 2 ? m : 99999) }
    ')
    if [ "${used:-99999}" -lt 2000 ]; then ok=$((ok + 1)); else ok=0; fi
    sleep 15
  done
}

merge() {
  local m=${1}_${2}
  [ -d "exps/$1/ckpt/global_step_$2" ] || { log "no checkpoint for $m"; return 1; }
  flock diag/.merge.lock bash -c "[ -s diag/merged/$m/model.safetensors ] || \
    env -u CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES='' python code/scripts/diag_merge_one.py $1 $2 2>&1 | grep -v device_mesh"
  [ -s "diag/merged/$m/model.safetensors" ] || { log "merge failed for $m"; return 1; }
}

eval_one() {
  local tag=$1 m=$2 data=$3 out=$4 n=$5 logdir=$6 gpu
  gpu=${GPUS%%,*}
  [ -f "$out/$m.parquet" ] && { log "skip eval $out/$m.parquet"; return 0; }
  wait_gpu
  log "eval $tag $m (n=$n) on HCU $gpu"
  env -u CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES=$gpu python code/scripts/diag_eval.py \
    --model "diag/merged/$m" --data "$data" --n "$n" --out "$out/$m.parquet" \
    > "$logdir/${tag}_${m}.txt" 2>&1 < /dev/null
  if [ "$tag" = val ]; then
    grep -h "greedy .*avg" "$logdir/${tag}_${m}.txt" | sed "s/^/[s6h3_hygon] /" >> diag/summary.txt
  fi
  [ -f "$out/$m.parquet" ] || { log "FAIL eval $out/$m.parquet"; return 1; }
  log "done eval $out/$m.parquet"
}

rescore_val() {
  HIP_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' flock diag/.rescore.lock python code/scripts/diag_rescore.py > "logs/diag_rescore_hygon_h3_23.log" 2>&1
  log "rescored val: $(($(wc -l < diag/scores_both.csv) - 1)) models"
}

rescore_test_s6() {
  HIP_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' DIAG_EVAL=diag/test_stage6 DIAG_DATA=data/test_all.parquet DIAG_SCORES=diag/scores_test_stage6 \
    DIAG_CSV=diag/scores_test_stage6.csv \
    flock diag/.rescore.lock python code/scripts/diag_rescore.py > "logs/diag_rescore_test_s6_hygon_23.log" 2>&1
  log "rescored test_stage6: $(ls diag/scores_test_stage6/*.parquet 2>/dev/null | wc -l) models"
}

done_at() { [ "$(cat "exps/$1/ckpt/latest_checkpointed_iteration.txt" 2>/dev/null)" = "200" ]; }

run_dr_exp() {
  env -u LR -u SCHED -u REWARD -u BSZ -u ROLLOUT_N -u PILOT -u TIM -u SUFFIX -u PRIOR_A -u PRIOR_B -u RESUME -u VAL0 -u TEST_FREQ -u SAVE_FREQ \
    GPUS="$GPUS" "$@" bash code/run_exp.sh algorithm.norm_adv_by_std_in_grpo=False > /dev/null
}

train_and_eval() {
  local exp=$1 grp=$2 seed=$3 try
  if ! done_at "$exp"; then
    for try in 1 2; do
      wait_gpu
      [ -d "exps/$exp" ] && mv "exps/$exp" "exps/_aborted/${exp}_$(date +%m%d%H%M%S)"
      log "start $exp on HCUs $GPUS (try $try)"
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
  eval_one val "${exp}_200" "$ROOT/data/val.parquet" diag/eval 32 diag/logs_hygon_h3 && rescore_val
  eval_one test "${exp}_200" "$ROOT/data/test_all.parquet" diag/test_stage6 16 diag/logs_test_stage6 && rescore_test_s6
}

log "queue_hygon_h3_23 (lane 2, HCUs $GPUS) resumes: G11dr_s1, G0dr_s2, G11dr_s2"
train_and_eval G11dr_s1 G11 1
train_and_eval G0dr_s2  G0  2
train_and_eval G11dr_s2 G11 2
log "queue_hygon_h3_23 (lane 2) ALL DONE"
