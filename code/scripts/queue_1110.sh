#!/bin/bash
# Stage-3 queue (research/EVAL_20261110.md, section 4; research/PLAN.md, 11 月 10 日更新). One process per GPU pair:
#   setsid nohup bash code/scripts/queue_1110.sh A > logs/queue_1110A.log 2>&1 < /dev/null &    # GPUs 0,1
#   setsid nohup bash code/scripts/queue_1110.sh B > logs/queue_1110B.log 2>&1 < /dev/null &    # GPUs 2,3
# A lane waits for the stage-2A queue on its GPUs, then runs frozen-model diagnostics and training back to back.
# Every step skips what is already done, so a lane can be restarted. GPUs 4-7 are never used, and nothing is
# ever killed: if the lane's GPUs are busy it waits.
set -uo pipefail
ROOT=/home/tione/notebook/rlvr_alloc
cd $ROOT; source .venv_pin/bin/activate
LANE=${1:?A or B}
case $LANE in
  A) GPUS=0,1; WAIT="[q]ueue_lr.sh G0:0:5e-6 G10:0:5e-6" ;;
  B) GPUS=2,3; WAIT="[q]ueue_lr.sh G0:1:5e-6 G10:1:5e-6" ;;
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

B256_PAT="alloc/gen_responses_cum:6144 alloc/n_mean:8.0"
G11_PAT="alloc/gen_responses_cum:3072 alloc/n_max:16 alloc/n_min:4"

log "lane $LANE (GPUs $GPUS): waiting for the stage-2A queue"
while pgrep -f "$WAIT" > /dev/null; do sleep 60; done
log "stage-2A queue on GPUs $GPUS has ended"

if [ $LANE = B ]; then
  # A2: stage-2A end points (G10lr5cos_s2 finishes later on lane A and is evaluated there)
  diag_runs cos200 200 G0lr5cos_s0 G1lr5cos_s0 G10lr5cos_s0 G0lr5cos_s1 G1lr5cos_s1 G10lr5cos_s1 G0lr5cos_s2 G1lr5cos_s2
  # A1: the six lr 1e-6 groups that only have greedy validation so far
  diag_runs old200 200 G2_s0 G7_s0 G3_s0 G8_s0 G4_s0 G9_s0 G2_s1 G7_s1 G3_s1 G8_s1 G4_s1 G9_s1 \
    G2_s2 G7_s2 G3_s2 G8_s2 G4_s2 G9_s2
  # B2: information-optimal allocation, lr 1e-6 like G7
  if smoke G11 "$G11_PAT" GROUP=G11; then
    for s in 0 1 2; do train G11_s$s GROUP=G11 SEED=$s; done
    diag_runs g11 200 G11_s0 G11_s1 G11_s2
  fi
  # B1, third seed: uniform GRPO with 256 prompts per step
  if smoke b256 "$B256_PAT" GROUP=G0 BSZ=256; then
    train G0b256_s2 GROUP=G0 BSZ=256 SEED=2
    diag_runs b256B 200 G0b256_s2
  fi
else
  # A2 (last seed), A3 (weight averages over seeds), A4 (training prompts through the diagnostic path)
  for r in G0lr5cos_s0 G0lr5cos_s1 G0lr5cos_s2 G10lr5cos_s2; do merge $r 200; done
  soup() { CUDA_VISIBLE_DEVICES="" flock diag/.merge.lock python code/scripts/diag_soup.py "$@" || log "soup failed: $1"; }
  soup soup_G0lr5cos_200 G0lr5cos_s0_200 G0lr5cos_s1_200 G0lr5cos_s2_200
  soup soup_G0lr5_200 G0lr5_s0_200 G0lr5_s1_200 G0lr5_s2_200
  soup soup_G0lr5_100 G0lr5_s0_100 G0lr5_s1_100 G0lr5_s2_100
  printf "%s\n" G10lr5cos_s2_200 soup_G0lr5cos_200 soup_G0lr5_200 soup_G0lr5_100 > diag/lists/soupA.txt
  evalq soupA
  python code/scripts/diag_train_subset.py
  printf "%s\n" G0lr5cos_s0_200 base G0_s0_200 > diag/lists/train500.txt
  evalq train500 $ROOT/data/diag_train500.parquet diag/eval_train
  rescore
  # B1: uniform GRPO with 256 prompts per step, lr 1e-6 (same generation as G1)
  if smoke b256 "$B256_PAT" GROUP=G0 BSZ=256; then
    for s in 0 1; do train G0b256_s$s GROUP=G0 BSZ=256 SEED=$s; done
    diag_runs b256A 200 G0b256_s0 G0b256_s1
  fi
  # A2, step 100 of the cosine runs: lowest priority, after training
  diag_runs cos100 100 G0lr5cos_s0 G1lr5cos_s0 G10lr5cos_s0 G0lr5cos_s1 G1lr5cos_s1 G10lr5cos_s1 \
    G0lr5cos_s2 G1lr5cos_s2 G10lr5cos_s2
fi
log "LANE $LANE ALL DONE"
