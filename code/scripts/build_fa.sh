set -x
cd /home/tione/notebook/rlvr_alloc
source .venv_pin/bin/activate
export UV_INDEX_URL=http://mirrors.tencentyun.com/pypi/simple
export FLASH_ATTENTION_FORCE_BUILD=TRUE CUDA_HOME=/usr/local/cuda MAX_JOBS=96 TORCH_CUDA_ARCH_LIST=12.0 FLASH_ATTN_CUDA_ARCHS=120 NVCC_THREADS=4
uv pip install --allow-insecure-host mirrors.tencentyun.com ninja packaging wheel psutil
uv pip install --allow-insecure-host mirrors.tencentyun.com --no-build-isolation -v flash-attn
python -c "import flash_attn, torch; print(\"FA\", flash_attn.__version__)"
echo FA_DONE
