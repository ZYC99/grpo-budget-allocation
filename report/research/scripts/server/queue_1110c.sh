#!/bin/bash
# Follow-up to queue_1110.sh (research/PLAN.md, 11 月 10 日 21:00): uniform GRPO with 256 prompts per step under the
# cosine schedule of stage 2A, the equal-generation control for G1lr5cos. One process per GPU pair:
#   setsid nohup bash code/scripts/queue_1110c.sh A 4092852 > logs/queue_1110cA.log 2>&1 < /dev/null &   # GPUs 0,1
#   setsid nohup bash code/scripts/queue_1110c.sh B 4092853 > logs/queue_1110cB.log 2>&1 < /dev/null &   # GPUs 2,3
# The second argument is the pid of the queue_1110.sh lane on the same GPUs; this script starts when it has exited.
# Same rules as queue_1110.sh: finished work is skipped, GPUs 4-7 are never used, nothing is ever killed.
set -uo pipefail
ROOT=/home/tione/notebook/rlvr_alloc
cd $ROOT; source .venv_pin/bin/activate
LANE=${1:?A or B}
PREV=${2:?pid of the queue_1110.sh lane on these GPUs}
case $LANE in
  A) GPUS=0,1; SEEDS="0 1" ;;
  B) GPUS=2,3; SEEDS="2" ;;
  *) echo "lane must be A or B" >&2; exit 1 ;;
esac
mkdir -p diag/lists diag/logs1110 diag/eval_train exps/_aborted
log() { echo "[$(date '+%F %T')] $*"; }

wait_gpu() {  # both GPUs of the lane below 2 GB, three checks in a row
  local ok=0 used
  while [ $ok -lt 3 ]; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPUS | sort -n | tail -1)
    if [ "${used:-99999}" -lt 2000 ]; then ok=$((ok + 1)); else ok=0; fi
    sleep 20
  done
}

merge() {  # merge RUN STEP -> diag/merged/RUN_STEP in fp32; one merge at a time across both lanes
  local m=$1_$2
  [ -d exps/$1/ckpt/global_step_$2 ] || { log "no checkpoint for $m"; return 1; }
  flock diag/.merge.lock bash -c "[ -s diag/merged/$m/model.safetensors ] || \
    CUDA_VISIBLE_DEVICES='' python code/scripts/diag_merge_one.py $1 $2 2>&1 | grep -v device_mesh"
  [ -s diag/merged/$m/model.safetensors ] || { log "merge failed for $m"; return 1; }
}

evalq() {  # evalq LIST [DATA OUTDIR]: models in diag/lists/LIST.txt, one GPU each; a second pass retries failures
  local list=diag/lists/$1.txt data=${2:-$ROOT/data/val.parquet} out=${3:-diag/eval} pass k gpu
  wait_gpu
  log "eval $1 ($(wc -l < $list) models) on GPUs $GPUS"
  for pass in 1 2; do
    k=0
    for gpu in ${GPUS//,/ }; do
      (
        i=0
        while read -r m; do
          if [ $((i % 2)) -eq $k ] && [ ! -f $out/$m.parquet ] && [ -d diag/merged/$m ]; then
            CUDA_VISIBLE_DEVICES=$gpu python code/scripts/diag_eval.py --model diag/merged/$m --data $data \
              --out $out/$m.parquet > diag/logs1110/$1_$m.txt 2>&1 < /dev/null
            grep -h "greedy .*avg" diag/logs1110/$1_$m.txt | sed "s/^/[$1] /" >> diag/summary.txt
          fi
          i=$((i + 1))
        done < $list
      ) &
      k=$((k + 1))
    done
    wait
  done
  local missing=0
  while read -r m; do [ -f $out/$m.parquet ] || { missing=$((missing + 1)); log "MISSING $out/$m.parquet"; }; done < $list
  log "eval $1 finished, $missing missing"
}

rescore() {  # both scorers, validation and training-prompt sets; cached per model, one at a time across lanes
  flock diag/.rescore.lock python code/scripts/diag_rescore.py > logs/diag_rescore_1110$LANE.log 2>&1
  if ls diag/eval_train/*.gen.pkl > /dev/null 2>&1; then
    DIAG_EVAL=diag/eval_train DIAG_DATA=data/diag_train500.parquet DIAG_SCORES=diag/scores_train \
      DIAG_CSV=diag/scores_train.csv flock diag/.rescore.lock python code/scripts/diag_rescore.py \
      > logs/diag_rescore_train_1110$LANE.log 2>&1
  fi
  log "rescored: $(($(wc -l < diag/scores_both.csv) - 1)) models in diag/scores_both.csv"
}

done_at() { [ "$(cat exps/$1/ckpt/latest_checkpointed_iteration.txt 2>/dev/null)" = "200" ]; }

run_exp() {  # run_exp VAR=value ... : run_exp.sh with a clean set of switches
  env -u LR -u SCHED -u REWARD -u BSZ -u SUFFIX -u PRIOR_A -u PRIOR_B -u RESUME -u VAL0 -u TEST_FREQ -u SAVE_FREQ \
    GPUS=$GPUS "$@" bash code/run_exp.sh > /dev/null
}

smoke() {  # smoke NAME "PATTERN ..." VAR=value ... : 3 steps, no validation, no checkpoint; every pattern must be in step 3
  local exp=smoke_$1 pats=$2 line p; shift 2
  [ -f exps/$exp/SMOKE_OK ] && return 0
  wait_gpu
  [ -d exps/$exp ] && mv exps/$exp exps/_aborted/${exp}_$(date +%m%d%H%M%S)
  log "smoke $exp on GPUs $GPUS"
  run_exp "$@" SEED=0 EXP=$exp STEPS=3 VAL0=False TEST_FREQ=-1 SAVE_FREQ=-1
  line=$(grep -m1 "step:3 - " exps/$exp/train.log)
  [ -n "$line" ] || { log "SMOKE FAIL $exp: step 3 not reached"; return 1; }
  for p in $pats; do
    echo "$line" | grep -q -- "$p" || { log "SMOKE FAIL $exp: '$p' not in step 3"; return 1; }
  done
  touch exps/$exp/SMOKE_OK
  log "SMOKE OK $exp"
}

train() {  # train EXP VAR=value ... : 200 steps; a failed run is archived and started again from scratch once
  local exp=$1 try; shift
  done_at $exp && { log "skip $exp"; return 0; }
  for try in 1 2; do
    wait_gpu
    [ -d exps/$exp ] && mv exps/$exp exps/_aborted/${exp}_$(date +%m%d%H%M%S)
    log "start $exp on GPUs $GPUS (try $try)"
    run_exp "$@" EXP=$exp STEPS=200
    if done_at $exp; then
      date '+%F %T' > exps/$exp/DONE
      log "done  $exp"
      return 0
    fi
    log "FAIL  $exp (try $try, see exps/$exp/train.log)"
  done
  return 1
}

diag_runs() {  # diag_runs LIST STEP RUN ... : merge, evaluate on the validation set, rescore
  local list=$1 step=$2 r; shift 2
  : > diag/lists/$list.txt
  for r in "$@"; do merge $r $step && echo ${r}_$step >> diag/lists/$list.txt; done
  evalq $list
  rescore
}

log "lane $LANE (GPUs $GPUS): waiting for queue_1110.sh (pid $PREV)"
while grep -qa "queue_1110.sh" /proc/$PREV/cmdline 2>/dev/null; do sleep 60; done
log "queue_1110.sh on GPUs $GPUS has ended"

RUNS=""
for s in $SEEDS; do
  train G0b256lr5cos_s$s GROUP=G0 BSZ=256 LR=5e-6 SCHED=cos SEED=$s && RUNS="$RUNS G0b256lr5cos_s$s"
done
[ -n "$RUNS" ] && diag_runs b256cos$LANE 200 $RUNS
log "LANE $LANE (follow-up) ALL DONE"
