#!/bin/bash
# GRPO baseline (G0). Usage: GPUS=3,4 STEPS=10 EXP=smoke_g0 bash run_grpo.sh [extra hydra overrides]
set -x
ROOT=/home/tione/notebook/rlvr_alloc
source $ROOT/.venv_pin/bin/activate
export CUDA_VISIBLE_DEVICES=${GPUS:-3,4}
NGPU=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
export VLLM_USE_V1=1 HYDRA_FULL_ERROR=1 RAY_DEDUP_LOGS=0
EXP=${EXP:-smoke_g0}
mkdir -p $ROOT/exps/$EXP

python -m verl.trainer.main_ppo \
  trainer.use_v1=False \
  algorithm.adv_estimator=grpo \
  algorithm.norm_adv_by_std_in_grpo=True \
  algorithm.use_kl_in_reward=False \
  data.train_files=$ROOT/data/train.parquet \
  data.val_files=$ROOT/data/val.parquet \
  data.train_batch_size=${BSZ:-128} \
  data.max_prompt_length=1024 \
  data.max_response_length=3072 \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  data.seed=${SEED:-0} \
  actor_rollout_ref.model.path=$ROOT/models/Qwen2.5-Math-1.5B \
  custom_reward_function.path=$ROOT/scripts/reward.py \
  custom_reward_function.name=compute_score \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=64 \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=24576 \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.clip_ratio_low=0.2 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
  actor_rollout_ref.rollout.val_kwargs.n=1 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=False \
  trainer.n_gpus_per_node=$NGPU \
  trainer.nnodes=1 \
  trainer.total_training_steps=${STEPS:-10} \
  trainer.val_before_train=${VAL0:-False} \
  trainer.test_freq=${TEST_FREQ:--1} \
  trainer.save_freq=-1 \
  trainer.logger='["console","tensorboard"]' \
  trainer.project_name=rlvr_alloc \
  trainer.experiment_name=$EXP \
  trainer.default_local_dir=$ROOT/exps/$EXP/ckpt \
  "$@" 2>&1 | tee $ROOT/exps/$EXP/train.log
