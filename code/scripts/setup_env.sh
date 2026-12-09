set -x
cd /home/tione/notebook/rlvr_alloc
export UV_INDEX_URL=http://mirrors.tencentyun.com/pypi/simple
export UV_HTTP_TIMEOUT=600
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install --allow-insecure-host mirrors.tencentyun.com "vllm==0.32.0"
uv pip install --allow-insecure-host mirrors.tencentyun.com "verl==0.9.1" math-verify pandas pyarrow wandb tensorboard
python -c "import torch,vllm,verl;print(torch.__version__,torch.version.cuda,vllm.__version__,verl.__version__, torch.cuda.get_device_capability(0))"
echo SETUP_DONE
