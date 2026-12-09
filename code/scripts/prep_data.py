"""Convert DAPO-Math-17k + eval sets into verl parquet with a shared prompt template.

All splits use data_source="math_dapo" so verl scores them with math_dapo.compute_score
(extracts the final "Answer: ..." line).
"""
import glob
import pandas as pd

ROOT = "/home/tione/notebook/rlvr_alloc/data"
TEMPLATE = ("Solve the following math problem step by step. The last line of your response should be of the form "
            "Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n{q}\n\n"
            "Remember to put your answer on its own line after \"Answer:\".")


def load(name):
    files = sorted(glob.glob(f"{ROOT}/{name}/**/*.parquet", recursive=True)) or \
            sorted(glob.glob(f"{ROOT}/{name}/**/*.jsonl", recursive=True)) or \
            sorted(glob.glob(f"{ROOT}/{name}/**/*.json", recursive=True))
    assert files, f"no data files for {name}"
    if files[0].endswith(".parquet"):
        return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return pd.concat([pd.read_json(f, lines=f.endswith(".jsonl")) for f in files], ignore_index=True)


def pick(row, keys):
    for k in keys:
        if k in row and row[k] is not None and str(row[k]).strip():
            return str(row[k]).strip()
    raise KeyError(f"none of {keys} in {list(row.keys())}")


def clean_answer(a):
    a = a.strip()
    if a.startswith("\\boxed{") and a.endswith("}"):
        a = a[len("\\boxed{"):-1].strip()
    try:  # "27.0" -> "27"
        f = float(a)
        if f.is_integer():
            a = str(int(f))
    except ValueError:
        pass
    return a


def to_verl(df, split, qkeys, akeys):
    rows = []
    for i, r in enumerate(df.to_dict("records")):
        q, a = pick(r, qkeys), clean_answer(pick(r, akeys))
        rows.append({
            "data_source": "math_dapo",
            "prompt": [{"role": "user", "content": TEMPLATE.format(q=q)}],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": a},
            "extra_info": {"split": split, "index": i},
        })
    return pd.DataFrame(rows)


def last_boxed(s):
    """Content of the last \\boxed{...} in s (brace-matched), or None."""
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(s)):
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        if depth == 0:
            return s[j + 1:k].strip()
    return None


def norm_q(q):
    return " ".join(q.split()).lower()


# Train pool 1: DAPO-Math-17k ships ~100x duplicated rows; keep the unique problems.
dapo = load("DAPO-Math-17k")
dapo["_q"] = dapo["prompt"].map(lambda p: p[0]["content"])
dapo = dapo.drop_duplicates("_q").reset_index(drop=True)
pool = [{"q_full": r["_q"], "q_key": norm_q(r["_q"]), "answer": r["reward_model"]["ground_truth"],
         "source": "dapo", "level": -1} for r in dapo.to_dict("records")]

# Train pool 2: MATH train, Level 3-5 (the aggregated data/ folder only; subject folders duplicate it).
math_tr = pd.read_parquet(glob.glob(f"{ROOT}/MATH-lighteval/data/train-*.parquet")[0])
n_nobox = 0
for r in math_tr.to_dict("records"):
    if r["level"] not in ("Level 3", "Level 4", "Level 5"):
        continue
    a = last_boxed(r["solution"])
    if not a:
        n_nobox += 1
        continue
    pool.append({"q_full": TEMPLATE.format(q=r["problem"].strip()), "q_key": norm_q(r["problem"]),
                 "answer": clean_answer(a), "source": "math", "level": int(r["level"][-1])})
print("MATH L3-5 without \\boxed answer (dropped):", n_nobox)

# Decontaminate against every test set (exact match after whitespace/case normalisation).
test_keys = set()
for folder, qk in [("MATH-500", ["problem"]), ("aime24", ["problem", "question"]),
                   ("aime25", ["problem", "question"]), ("amc23", ["question", "problem"])]:
    test_keys |= {norm_q(pick(r, qk)) for r in load(folder).to_dict("records")}
before = len(pool)
pool = [p for p in pool if not any(p["q_key"] == k or (len(k) > 40 and k in p["q_key"]) for k in test_keys)]
print("decontaminated:", before - len(pool), "removed")

pool = pd.DataFrame(pool).drop_duplicates("q_key").sample(frac=1.0, random_state=0).reset_index(drop=True)
# Held-out validation slice for model selection (250 per source); benchmarks below are test-only.
val_idx = pool.groupby("source").head(250).index
val, train = pool.loc[val_idx], pool.drop(index=val_idx)
# Balance sources 1:1: base-model pass@8 shows 66% of DAPO problems all-wrong vs 32% for MATH L3-5,
# so the natural 77/23 mix would leave most groups with zero advantage. Downsample DAPO.
n_math = int((train["source"] == "math").sum())
train = pd.concat([train[train["source"] == "math"],
                   train[train["source"] == "dapo"].sample(n_math, random_state=0)]).sample(frac=1.0, random_state=0)


def to_parquet(d, split):
    out = pd.DataFrame({
        "data_source": "math_dapo",
        "prompt": [[{"role": "user", "content": q}] for q in d["q_full"]],
        "ability": "math",
        "reward_model": [{"style": "rule", "ground_truth": a} for a in d["answer"]],
        "extra_info": [{"split": split, "index": i, "source": s, "level": int(l)}
                       for i, (s, l) in enumerate(zip(d["source"], d["level"]))],
    })
    out.to_parquet(f"{ROOT}/{split}.parquet")
    return out


train, val = to_parquet(train, "train"), to_parquet(val, "val")
print("train", len(train), "val", len(val))
print(pool.groupby(["source", "level"]).size())

evals = {
    "math500": ("MATH-500", ["problem"], ["answer"]),
    "aime24": ("aime24", ["problem", "question"], ["answer", "solution"]),
    "aime25": ("aime25", ["problem", "question"], ["answer"]),
    "amc23": ("amc23", ["question", "problem"], ["answer"]),
}
parts = []
for name, (folder, qk, ak) in evals.items():
    d = to_verl(load(folder), name, qk, ak)
    d.to_parquet(f"{ROOT}/{name}.parquet")
    parts.append(d)
    print(name, len(d), "| sample answer:", d.iloc[0]["reward_model"]["ground_truth"])
print(train.iloc[0]["prompt"][0]["content"][:400])
