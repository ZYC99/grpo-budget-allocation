set -x
cd /home/tione/notebook/rlvr_alloc
export UV_INDEX_URL=http://mirrors.tencentyun.com/pypi/simple UV_HTTP_TIMEOUT=600
uv venv .venv_pin --python 3.12
source .venv_pin/bin/activate
uv pip install --allow-insecure-host mirrors.tencentyun.com "verl[vllm]==0.9.1" math-verify pandas pyarrow tensorboard
python -c "import torch,vllm,verl,transformers;print(torch.__version__,torch.version.cuda,vllm.__version__,verl.__version__,transformers.__version__)"
echo SETUP_DONE
