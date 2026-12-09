#!/bin/bash
# Stage-5 queue (research/PLAN.md, 2026-11-19). One process per GPU pair, GPUs 0-3 only:
#   setsid nohup bash code/scripts/queue_1119.sh A > logs/queue_1119A.log 2>&1 < /dev/null &    # GPUs 0,1
#   setsid nohup bash code/scripts/queue_1119.sh B > logs/queue_1119B.log 2>&1 < /dev/null &    # GPUs 2,3
# Priority order:
#   P1 (Lane A): G12 (G11-corrected, lr 1e-6, s0..s2) -> G13 (G11-reweight-only, lr 1e-6, s0..s2)
#   P2 (Lane B first, then A/B): TIM causal intervention (k3_rs + token_tis) on 400-step high-LR (s1 first, then s0, s2)
#   P3 (Lane B): Equal-budget B vs G control (BSZ=256, ROLLOUT_N=4, cos 5e-6, s0..s2)
# Rules: finished work is skipped, nothing is ever killed, a busy GPU pair is waited for, GPUs 4-7 are never touched.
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
mkdir -p logs diag/lists diag/logs1119 exps/_aborted

# Per-lane mutex so the same lane cannot be double-launched
exec 9>"$ROOT/logs/.queue_1119_${LANE}.lock"
if ! flock -n 9; then
  echo "[$(date '+%F %T')] lane $LANE already running (lock held)" >&2
  exit 1
fi

log() { echo "[$(date '+%F %T')] $*"; }

wait_gpu() {  # both GPUs of the lane below 2 GB, three checks in a row
  local ok=0 used
  while [ $ok -lt 3 ]; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPUS" | sort -n | tail -1)
    if [ "${used:-99999}" -lt 2000 ]; then ok=$((ok + 1)); else ok=0; fi
    sleep 20
  done
}

merge() {  # merge RUN STEP -> diag/merged/RUN_STEP in fp32; one merge at a time across both lanes
  local m=${1}_${2}
  [ -d "exps/$1/ckpt/global_step_$2" ] || { log "no checkpoint for $m"; return 1; }
  flock diag/.merge.lock bash -c "[ -s diag/merged/$m/model.safetensors ] || \
    CUDA_VISIBLE_DEVICES='' python code/scripts/diag_merge_one.py $1 $2 2>&1 | grep -v device_mesh"
  [ -s "diag/merged/$m/model.safetensors" ] || { log "merge failed for $m"; return 1; }
}

evalq() {  # evalq LIST [DATA OUTDIR]: models in diag/lists/LIST.txt, one GPU each; a second pass retries failures
  local list=diag/lists/$1.txt data=${2:-$ROOT/data/val.parquet} out=${3:-diag/eval} pass k gpu
  wait_gpu
  log "eval $1 ($(wc -l < "$list") models) on GPUs $GPUS"
  for pass in 1 2; do
    k=0
    for gpu in ${GPUS//,/ }; do
      (
        i=0
        while read -r m; do
          [ -z "$m" ] && continue
          if [ $((i % 2)) -eq $k ] && [ ! -f "$out/$m.parquet" ] && [ -d "diag/merged/$m" ]; then
            CUDA_VISIBLE_DEVICES=$gpu python code/scripts/diag_eval.py --model "diag/merged/$m" --data "$data" \
              --out "$out/$m.parquet" > "diag/logs1119/${1}_${m}.txt" 2>&1 < /dev/null
            grep -h "greedy .*avg" "diag/logs1119/${1}_${m}.txt" | sed "s/^/[$1] /" >> diag/summary.txt
          fi
          i=$((i + 1))
        done < "$list"
      ) &
      k=$((k + 1))
    done
    wait
  done
  local missing=0
  while read -r m; do
    [ -z "$m" ] && continue
    [ -f "$out/$m.parquet" ] || { missing=$((missing + 1)); log "MISSING $out/$m.parquet"; }
  done < "$list"
  log "eval $1 finished, $missing missing"
}

rescore() {  # both scorers, validation set; cached per model, one at a time across lanes
  flock diag/.rescore.lock python code/scripts/diag_rescore.py > "logs/diag_rescore_1119${LANE}.log" 2>&1
  log "rescored: $(($(wc -l < diag/scores_both.csv) - 1)) models in diag/scores_both.csv"
}

done_at() { [ "$(cat "exps/$1/ckpt/latest_checkpointed_iteration.txt" 2>/dev/null)" = "${STEPS_TOTAL:-200}" ]; }

run_exp() {  # run_exp VAR=value ... : run_exp.sh with a clean set of switches
  env -u LR -u SCHED -u REWARD -u BSZ -u ROLLOUT_N -u PILOT -u TIM -u SUFFIX -u PRIOR_A -u PRIOR_B -u RESUME -u VAL0 -u TEST_FREQ -u SAVE_FREQ \
    GPUS="$GPUS" "$@" bash code/run_exp.sh > /dev/null
}

smoke() {  # smoke NAME "PATTERN ..." VAR=value ... : 3 steps, no validation, no checkpoint; every pattern must be in step 3
  local exp=smoke_$1 pats=$2 line p; shift 2
  [ -f "exps/$exp/SMOKE_OK" ] && { log "skip smoke $exp"; return 0; }
  wait_gpu
  [ -d "exps/$exp" ] && mv "exps/$exp" "exps/_aborted/${exp}_$(date +%m%d%H%M%S)"
  log "smoke $exp on GPUs $GPUS"
  run_exp "$@" SEED=0 EXP="$exp" STEPS=3 VAL0=False TEST_FREQ=-1 SAVE_FREQ=-1
  line=$(grep -m1 "step:3 - " "exps/$exp/train.log" 2>/dev/null || true)
  [ -n "$line" ] || { log "SMOKE FAIL $exp: step 3 not reached"; return 1; }
  for p in $pats; do
    echo "$line" | grep -q -- "$p" || { log "SMOKE FAIL $exp: '$p' not in step 3"; return 1; }
  done
  touch "exps/$exp/SMOKE_OK"
  log "SMOKE OK $exp"
}

train() {  # train EXP VAR=value ... : STEPS_TOTAL steps (default 200); a failed run is archived and restarted once
  local exp=$1 try; shift
  done_at "$exp" && { log "skip $exp"; return 0; }
  for try in 1 2; do
    wait_gpu
    [ -d "exps/$exp" ] && mv "exps/$exp" "exps/_aborted/${exp}_$(date +%m%d%H%M%S)"
    log "start $exp on GPUs $GPUS (try $try)"
    run_exp "$@" EXP="$exp" STEPS="${STEPS_TOTAL:-200}" SAVE_FREQ="${SAVE_FREQ_VAL:-200}"
    if done_at "$exp"; then
      date '+%F %T' > "exps/$exp/DONE"
      log "done  $exp"
      return 0
    fi
    log "FAIL  $exp (try $try, see exps/$exp/train.log)"
  done
  return 1
}

diag_runs() {  # diag_runs LIST STEP RUN ... : merge, evaluate on the validation set, rescore
  local list=$1 step=$2 r; shift 2
  : > "diag/lists/$list.txt"
  for r in "$@"; do
    merge "$r" "$step" && echo "${r}_${step}" >> "diag/lists/$list.txt"
  done
  if [ -s "diag/lists/$list.txt" ]; then
    evalq "$list"
    rescore
  fi
}

train_group() {  # train_group LIST STEP "RUN ..." GROUP=Gxx VAR=value ...
  local list=$1 step=$2 names=$3 r ok=""; shift 3
  for r in $names; do
    STEPS_TOTAL=$step train "$r" "$@" SEED="${r##*_s}" && ok="$ok $r"
  done
  [ -n "$ok" ] && diag_runs "$list" "$step" $ok
}

log "lane $LANE (GPUs $GPUS) starts (stage 5)"
if [ "$LANE" = A ]; then
  # P1a: G11-corrected (G12) at lr 1e-6 (decoupling sampling vs implicit reweighting)
  if smoke G12 "alloc/n_max:16 alloc/n_min:4 weight/scale_min:0." GROUP=G12; then
    train_group g12_1e6 200 "G12_s0 G12_s1 G12_s2" GROUP=G12 LR=1e-6
  fi
  # P1b: G11-reweight-only (G13) at lr 1e-6 (uniform sampling, fisher loss weights)
  if smoke G13 "alloc/n_max:8 alloc/n_min:8 weight/scale_min:0." GROUP=G13; then
    train_group g13_1e6 200 "G13_s0 G13_s1 G13_s2" GROUP=G13 LR=1e-6
  fi
  # P2b: TIM causal intervention on 400-step high-LR seed 0 (matched to G0lr5cos400_s0)
  if smoke G0tis "rollout_corr/rollout_is_mean: rollout_corr/rollout_rs_seq_mean_k3_masked_fraction:" GROUP=G0 LR=5e-6 SCHED=cos TIM=k3tis; then
    train_group s400tis_s0 400 "G0lr5cos400tis_s0" GROUP=G0 LR=5e-6 SCHED=cos TIM=k3tis
  fi
else
  # P2a (highest-signal fast check): TIM causal intervention on the exact collapsed seed 1
  if smoke G0tis "rollout_corr/rollout_is_mean: rollout_corr/rollout_rs_seq_mean_k3_masked_fraction:" GROUP=G0 LR=5e-6 SCHED=cos TIM=k3tis; then
    train_group s400tis_s1 400 "G0lr5cos400tis_s1" GROUP=G0 LR=5e-6 SCHED=cos TIM=k3tis
  fi
  # P3: Equal-budget B vs G geometry (BSZ=256, G=4 -> 1024 rollouts/step, cosine 5e-6)
  if smoke G0b256g4 "alloc/n_mean:4.0 alloc/gen_responses_cum:3072" GROUP=G0 BSZ=256 ROLLOUT_N=4 PILOT=2 LR=5e-6 SCHED=cos; then
    train_group b256g4_cos 200 "G0b256g4lr5cos_s0 G0b256g4lr5cos_s1 G0b256g4lr5cos_s2" GROUP=G0 BSZ=256 ROLLOUT_N=4 PILOT=2 LR=5e-6 SCHED=cos
  fi
  # P2c: TIM causal intervention on 400-step high-LR seed 2 (matched to G0lr5cos400_s2)
  if smoke G0tis "rollout_corr/rollout_is_mean: rollout_corr/rollout_rs_seq_mean_k3_masked_fraction:" GROUP=G0 LR=5e-6 SCHED=cos TIM=k3tis; then
    train_group s400tis_s2 400 "G0lr5cos400tis_s2" GROUP=G0 LR=5e-6 SCHED=cos TIM=k3tis
  fi
fi
log "LANE $LANE (stage 5) ALL DONE"
