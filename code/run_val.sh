#!/bin/bash
# Copy of run_exp.sh that only runs the training-time validation on MODEL and dumps generations (diagnosis of the eval gap).
# One experiment group of PLAN.md §4. Usage:
#   GROUP=G2 SEED=0 GPUS=6,7 STEPS=200 bash run_exp.sh [extra hydra overrides]
# Every group shares the same budget per step (BSZ prompts x 8 responses), one update per step,
# the same data, reward and evaluation; only +alloc.* (and the advantage normaliser for G6) differ.
set -euo pipefail
ROOT=/home/tione/notebook/rlvr_alloc
CODE=$ROOT/code
source $ROOT/.venv_pin/bin/activate
export PYTHONPATH=$CODE:${PYTHONPATH:-}
export CUDA_VISIBLE_DEVICES=${GPUS:-6,7}
NGPU=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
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
  *) echo "unknown GROUP $GROUP" >&2; exit 1 ;;
esac
# G0-G6: empirical-Bayes prior, Beta moments of the base model's pass@8 on 1,000 training prompts (exps/passrate).
# G7-G10: Jeffreys. The rate distribution drifts to both ends during training, and a prior fixed at mean 0.13
# makes prompts that are by then always right look medium (scripts/headroom_sim.py).
case $GROUP in G7|G8|G9|G10) DEF_A=0.5 DEF_B=0.5 ;; *) DEF_A=0.81 DEF_B=5.29 ;; esac
ALLOC="$ALLOC +alloc.prior_a=${PRIOR_A:-$DEF_A} +alloc.prior_b=${PRIOR_B:-$DEF_B}"
EXP=${EXP:-${GROUP}_s${SEED}}
OUT=$ROOT/diag/valonly/$EXP
mkdir -p $OUT
# unique weight-sync socket per run (scripts/patch_verl.py): every local Ray cluster starts at job id 01000000
export VERL_ZMQ_TAG=${EXP}_$$
git -C $CODE rev-parse HEAD > $OUT/code_version 2>/dev/null || true
echo "$0 GROUP=$GROUP SEED=$SEED GPUS=$CUDA_VISIBLE_DEVICES $*" > $OUT/command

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
  actor_rollout_ref.model.path=${MODEL:?set MODEL} trainer.val_only=True trainer.validation_data_dir=$OUT/valgen \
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
  actor_rollout_ref.rollout.n=8 \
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
