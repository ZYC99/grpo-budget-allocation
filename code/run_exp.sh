#!/bin/bash
# One experiment group of PLAN.md §4. Usage:
#   GROUP=G2 SEED=0 GPUS=6,7 STEPS=200 bash run_exp.sh [extra hydra overrides]
# Every group shares the same budget per step (BSZ prompts x 8 responses), one update per step,
# the same data, reward and evaluation; only +alloc.* (and the advantage normaliser for G6) differ.
set -euo pipefail
ROOT=/home/tione/notebook/rlvr_alloc
CODE=$ROOT/code
source $ROOT/.venv_pin/bin/activate
export PYTHONPATH=$CODE:${PYTHONPATH:-}
GPUS_SEL=${GPUS:-6,7}
if [ -x /opt/hyhal/bin/hy-smi ]; then
  unset CUDA_VISIBLE_DEVICES
  export HIP_VISIBLE_DEVICES=$GPUS_SEL
else
  export CUDA_VISIBLE_DEVICES=$GPUS_SEL
fi
NGPU=$(echo "$GPUS_SEL" | tr ',' '\n' | wc -l)
export VLLM_USE_V1=1 HYDRA_FULL_ERROR=1 RAY_DEDUP_LOGS=0

GROUP=${GROUP:?set GROUP=G0..G6}
SEED=${SEED:-0}
BSZ=${BSZ:-128}
case $GROUP in
  G0)  ALLOC="+alloc.rule=uniform +alloc.weight=implicit" ;;
  G1)  ALLOC="+alloc.rule=ds +alloc.weight=implicit" ;;
  G2)  ALLOC="+alloc.rule=p1p +alloc.weight=implicit" ;;
  G3)  ALLOC="+alloc.rule=p1p +alloc.weight=corrected" ;;
  G4)  ALLOC="+alloc.rule=uniform +alloc.weight=reweight +alloc.weight_rule=p1p" ;;
  G5)  ALLOC="+alloc.rule=neyman +alloc.weight=corrected" ;;
  G6a) ALLOC="+alloc.rule=p1p +alloc.weight=implicit algorithm.norm_adv_by_std_in_grpo=False" ;;
  G6b) ALLOC="+alloc.rule=neyman +alloc.weight=corrected algorithm.norm_adv_by_std_in_grpo=False" ;;
  G7)  ALLOC="+alloc.rule=hit +alloc.weight=implicit" ;;
  G8)  ALLOC="+alloc.rule=hit +alloc.weight=corrected" ;;
  G9)  ALLOC="+alloc.rule=uniform +alloc.weight=reweight +alloc.weight_rule=hit" ;;
  G10) ALLOC="+alloc.rule=uniform +alloc.weight=implicit +alloc.select_pool=2" ;;
  G11) ALLOC="+alloc.rule=fisher +alloc.weight=implicit" ;;
  G12) ALLOC="+alloc.rule=fisher +alloc.weight=corrected" ;;
  G13) ALLOC="+alloc.rule=uniform +alloc.weight=reweight +alloc.weight_rule=fisher" ;;
  *) echo "unknown GROUP $GROUP" >&2; exit 1 ;;
esac
# G0-G6: empirical-Bayes prior, Beta moments of the base model's pass@8 on 1,000 training prompts (exps/passrate).
# G7-G13: Jeffreys. The rate distribution drifts to both ends during training, and a prior fixed at mean 0.13
# makes prompts that are by then always right look medium (scripts/headroom_sim.py).
case $GROUP in G7|G8|G9|G10|G11|G12|G13) DEF_A=0.5 DEF_B=0.5 ;; *) DEF_A=0.81 DEF_B=5.29 ;; esac
ALLOC="$ALLOC +alloc.prior_a=${PRIOR_A:-$DEF_A} +alloc.prior_b=${PRIOR_B:-$DEF_B}"
ROLLOUT_N=${ROLLOUT_N:-8}
if [ -n "${PILOT:-}" ]; then
  ALLOC="$ALLOC +alloc.pilot=$PILOT"
fi
# TIM=k3tis: verl decoupled rollout correction (token-level TIS 2.0 + seq_mean_k3 RS 0.01) for training-inference mismatch.
case "${TIM:-none}" in
  none) ;;
  k3tis)
    ALLOC="$ALLOC algorithm.rollout_correction.rollout_is=token algorithm.rollout_correction.rollout_is_threshold=2.0 algorithm.rollout_correction.rollout_rs=seq_mean_k3 algorithm.rollout_correction.rollout_rs_threshold=0.01"
    ;;
  *) echo "unknown TIM ${TIM}" >&2; exit 1 ;;
esac
# REWARD=r1: math_dapo plus math_verify equivalence with a hard timeout. The default (strict) is plain math_dapo,
# which is what every run before 2026-11-08 used: verl 0.9.1 ignores the top-level custom_reward_function key below.
if [ "${REWARD:-strict}" = r1 ]; then
  ALLOC="$ALLOC reward.custom_reward_function.path=$CODE/scripts/reward_r1.py reward.custom_reward_function.name=compute_score"
fi
# SCHED=cos: cosine decay from LR to 0.1*LR over trainer.total_training_steps, no warmup.
if [ "${SCHED:-const}" = cos ]; then
  ALLOC="$ALLOC actor_rollout_ref.actor.optim.lr_scheduler_type=cosine actor_rollout_ref.actor.optim.min_lr_ratio=0.1"
fi
# Hygon DCU (ROCm/HIP): CuMem sleep mode requires NVIDIA libcudart; disable sleep and use 0.3 of 144 GB HBM.
# Keep /tmp for Ray/ZMQ AF_UNIX sockets (Linux 107-byte socket path limit).
if [ -x /opt/hyhal/bin/hy-smi ]; then
  unset TMPDIR TEMP TMP RAY_TMPDIR
  ALLOC="$ALLOC actor_rollout_ref.rollout.free_cache_engine=False +actor_rollout_ref.rollout.enable_sleep_mode=False actor_rollout_ref.rollout.gpu_memory_utilization=0.3"
fi
EXP=${EXP:-${GROUP}_s${SEED}}
OUT=$ROOT/exps/$EXP
mkdir -p $OUT
# unique weight-sync socket per run (scripts/patch_verl.py): every local Ray cluster starts at job id 01000000
export VERL_ZMQ_TAG=${EXP}_$$
git -C $CODE rev-parse HEAD > $OUT/code_version 2>/dev/null || true
echo "$0 GROUP=$GROUP SEED=$SEED BSZ=$BSZ ROLLOUT_N=$ROLLOUT_N PILOT=${PILOT:-4} LR=${LR:-1e-6} SCHED=${SCHED:-const} TIM=${TIM:-none} GPUS=$GPUS_SEL $*" > $OUT/command

cd $ROOT  # run dir: data/models live here; keep helper scripts out of it (Ray imports modules from cwd)
python -m alloc.main \
  trainer.use_v1=False \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files=$ROOT/data/train.parquet \
  data.val_files=$ROOT/data/val.parquet \
  data.train_batch_size=$BSZ \
  data.max_prompt_length=1024 \
  data.max_response_length=3072 \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  data.seed=$SEED \
  custom_reward_function.path=$CODE/scripts/reward.py \
  custom_reward_function.name=compute_score \
  actor_rollout_ref.model.path=$ROOT/models/Qwen2.5-Math-1.5B \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=${LR:-1e-6} \
  actor_rollout_ref.actor.ppo_mini_batch_size=$BSZ \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=24576 \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.clip_ratio_low=0.2 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.n=$ROLLOUT_N \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
  actor_rollout_ref.rollout.val_kwargs.n=1 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=False \
  actor_rollout_ref.rollout.seed=$SEED \
  trainer.n_gpus_per_node=$NGPU \
  trainer.nnodes=1 \
  trainer.total_training_steps=${STEPS:-200} \
  trainer.val_before_train=${VAL0:-True} \
  trainer.test_freq=${TEST_FREQ:-20} \
  trainer.save_freq=${SAVE_FREQ:-100} \
  trainer.logger='["console","tensorboard"]' \
  trainer.project_name=rlvr_alloc \
  trainer.experiment_name=$EXP \
  trainer.default_local_dir=$OUT/ckpt \
  trainer.resume_mode=${RESUME:-disable} \
  $ALLOC "$@" 2>&1 | tee $OUT/train.log
