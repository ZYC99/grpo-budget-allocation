ROOT = "/home/tione/notebook/rlvr_alloc"


def main():
    # setuptools may probe a module named "dl" while importing vLLM.
    # Importing this data-download utility must never start network requests.
    from huggingface_hub import snapshot_download

    for repo, kind in [("BytedTsinghua-SIA/DAPO-Math-17k", "dataset"),
                       ("HuggingFaceH4/MATH-500", "dataset"), ("math-ai/aime24", "dataset"),
                       ("math-ai/aime25", "dataset"), ("math-ai/amc23", "dataset")]:
        sub = "models" if kind == "model" else "data"
        try:
            p = snapshot_download(repo_id=repo, repo_type=kind, local_dir=f"{ROOT}/{sub}/{repo.split('/')[-1]}")
            print("OK", repo, p, flush=True)
        except Exception as e:
            print("FAIL", repo, repr(e)[:300], flush=True)


if __name__ == "__main__":
    main()
