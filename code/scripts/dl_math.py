from huggingface_hub import snapshot_download
p = snapshot_download(repo_id="DigitalLearningGmbH/MATH-lighteval", repo_type="dataset",
                      local_dir="/home/tione/notebook/rlvr_alloc/data/MATH-lighteval")
print("OK", p)
