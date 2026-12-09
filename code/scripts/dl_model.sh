set -e
D=/home/tione/notebook/rlvr_alloc/models/Qwen2.5-Math-1.5B
rm -rf $D && mkdir -p $D
for f in config.json generation_config.json merges.txt vocab.json tokenizer.json tokenizer_config.json model.safetensors LICENSE; do
  curl -sfL --retry 3 -o $D/$f "https://www.modelscope.cn/models/Qwen/Qwen2.5-Math-1.5B/resolve/master/$f" && echo "got $f"
done
ls -la $D
echo MODEL_DONE
