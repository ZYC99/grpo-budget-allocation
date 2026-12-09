#!/bin/bash
# Wait for the learning-rate runs, then evaluate frozen models on GPUs 0-3 only.
ROOT=/home/tione/notebook/rlvr_alloc
cd $ROOT; source .venv_pin/bin/activate
echo "[$(date '+%F %T')] waiting for G0lr3_s0 and G0lr5_s0"
while pgrep -f "[e]xperiment_name=G0lr[35]_s0 " > /dev/null; do sleep 60; done
while pgrep -f "[d]iag_weights.py" > /dev/null; do sleep 30; done
echo "[$(date '+%F %T')] runs ended"
for r in G0lr3_s0 G0lr5_s0; do
  for s in 100 200; do
    [ -d exps/$r/ckpt/global_step_$s ] && CUDA_VISIBLE_DEVICES="" python code/scripts/diag_merge_one.py $r $s 2>&1 | grep -v device_mesh
  done
done
ln -sfn $ROOT/models/Qwen2.5-Math-1.5B diag/merged/base
ls diag/merged > diag/models.txt
worker() {
  local gpu=$1 i=0
  while read -r m; do
    if [ $((i % 4)) -eq $gpu ] && [ ! -f diag/eval/$m.parquet ]; then
      CUDA_VISIBLE_DEVICES=$gpu python code/scripts/diag_eval.py --model diag/merged/$m --out diag/eval/$m.parquet 2>&1 | tail -1 | tee -a diag/summary.txt
    fi
    i=$((i + 1))
  done < diag/models.txt
}
for g in 0 1 2 3; do worker $g & done
wait
echo "[$(date '+%F %T')] ALL DONE $(ls diag/eval | wc -l) of $(wc -l < diag/models.txt)"
