"""Rollout paths of AllocRayPPOTrainer on a fake generator, no GPU. Needs verl: run on the server.

python -m pytest tests/test_trainer_paths.py -q
"""
import numpy as np
import pytest
import torch

pytest.importorskip("verl")
from verl import DataProto  # noqa: E402

from alloc.posterior import BetaPosterior  # noqa: E402
from alloc.trainer import AllocConfig, AllocRayPPOTrainer  # noqa: E402
from alloc.weighting import prompt_weights, sample_scale  # noqa: E402

B, G = 8, 8


class Cfg:
    class actor_rollout_ref:
        class rollout:
            n = G


def prompts(idx):
    idx = np.asarray(idx)
    return DataProto.from_dict(
        tensors={"dummy": torch.arange(len(idx)).float()},
        non_tensors={"extra_info": np.array([{"index": int(i), "level": 3} for i in idx], dtype=object),
                     "uid": np.array([str(i) for i in idx], dtype=object)},
        meta_info={"temperature": 1.0},
    )


def make(rate, **alloc):
    """Trainer whose fake generator answers prompt i correctly with probability rate(i)."""
    t = AllocRayPPOTrainer.__new__(AllocRayPPOTrainer)
    t.alloc = AllocConfig(prior_a=0.5, prior_b=0.5, **alloc)
    t.config = Cfg
    t.global_steps = 1
    t.posterior = BetaPosterior(discount=0.5, prior_a=0.5, prior_b=0.5)
    t.cum_gen_tokens = t.cum_gen_responses = 0
    t._covered = set()
    t.train_dataset = range(1000)
    rng = np.random.default_rng(0)

    def generate(rows, timing_raw):
        keys = [e["index"] for e in rows.non_tensor_batch["extra_info"]]
        ok = np.array([rng.random() < rate(k) for k in keys], dtype=float)
        scores = torch.zeros(len(keys), 4)
        scores[:, -1] = torch.as_tensor(ok * 2 - 1, dtype=torch.float32)
        return DataProto.from_dict(tensors={"rm_scores": scores, "responses": torch.ones(len(keys), 4),
                                            "attention_mask": torch.ones(len(keys), 8),
                                            "owner_key": torch.as_tensor(keys)})

    t._generate = generate
    t._get_gen_batch = lambda batch: prompts(t._prompt_keys(batch))
    return t


def rollout(t, idx):
    metrics = {}
    batch = prompts(idx)
    gen = t._get_gen_batch(batch)
    out = t._alloc_rollout(batch, gen, {}, metrics)
    return out[0], out[1], metrics


def test_hit_rollout_keeps_budget_and_alignment():
    t = make(lambda k: 0.0 if k < 4 else 0.5, rule="hit")
    batch, out, metrics = rollout(t, range(B))
    assert len(batch) == len(out) == B * G
    assert [e["index"] for e in batch.non_tensor_batch["extra_info"]] == out.batch["owner_key"].tolist()
    n = np.bincount(out.batch["owner_key"].numpy(), minlength=B)
    assert n[:4].mean() > n[4:].mean()  # all-wrong prompts received the top-up
    assert batch.non_tensor_batch["alloc_n"].tolist() == np.repeat(n, n).tolist()


def test_fisher_rollout_concentrates_on_mixed_pilots_and_keeps_budget():
    t = make(lambda k: 0.0 if k < 4 else 0.5, rule="fisher")
    batch, out, metrics = rollout(t, range(B))
    assert len(batch) == len(out) == B * G
    assert [e["index"] for e in batch.non_tensor_batch["extra_info"]] == out.batch["owner_key"].tolist()
    n = np.bincount(out.batch["owner_key"].numpy(), minlength=B)
    # budget 32, cap 12: three prompts are served (12, 12, 8), the other five keep only their pilot
    assert sorted(n.tolist()) == [4] * 5 + [12, 16, 16]
    assert n[4:].sum() >= n[:4].sum()  # prompts that can be mixed are served before the never-right ones
    assert batch.non_tensor_batch["alloc_n"].tolist() == np.repeat(n, n).tolist()


def test_reweight_hit_leaves_sampling_uniform():
    t = make(lambda k: 0.0 if k < 4 else 0.5, rule="uniform", weight="reweight", weight_rule="hit")
    batch, out, _ = rollout(t, range(B))
    assert np.bincount(out.batch["owner_key"].numpy()).tolist() == [G] * B
    w = batch.non_tensor_batch["alloc_w"].reshape(B, G)[:, 0]
    assert w[:4].mean() > w[4:].mean() and w.mean() == pytest.approx(1.0)


def test_reweight_fisher_leaves_sampling_uniform():
    t = make(lambda k: 0.0 if k < 4 else 0.5, rule="uniform", weight="reweight", weight_rule="fisher")
    batch, out, _ = rollout(t, range(B))
    assert np.bincount(out.batch["owner_key"].numpy()).tolist() == [G] * B
    w = batch.non_tensor_batch["alloc_w"].reshape(B, G)[:, 0]
    assert w[4:].mean() >= w[:4].mean() and w.mean() == pytest.approx(1.0)
    assert sorted((w * G).round().astype(int).tolist()) == [4] * 5 + [12, 16, 16]


def test_fisher_corrected_restores_equal_prompt_weights():
    t = make(lambda k: 0.0 if k < 4 else 0.5, rule="fisher", weight="corrected")
    batch, out, _ = rollout(t, range(B))
    n_per_row = batch.non_tensor_batch["alloc_n"]
    tok = np.full(len(n_per_row), 4.0)
    scale = sample_scale("corrected", tok, counts=n_per_row)
    pw = prompt_weights(scale, batch.non_tensor_batch["uid"], tok)
    assert np.allclose(pw, np.full(B, 1.0 / B))


def test_selection_drops_known_all_wrong_and_all_right_prompts():
    t = make(lambda k: 0.5, rule="uniform", select_pool=2)
    known_zero = list(range(B))
    t.posterior.update(known_zero, [0] * B, [8] * B)  # main batch: always wrong so far
    mixed = list(range(100, 100 + B))
    t.posterior.update(mixed, [4] * B, [8] * B)
    t._aux_batch = lambda: prompts(mixed)
    batch, out, metrics = rollout(t, known_zero)
    assert sorted({e["index"] for e in batch.non_tensor_batch["extra_info"]}) == mixed
    assert len(batch) == len(out) == B * G
    assert [e["index"] for e in batch.non_tensor_batch["extra_info"]] == out.batch["owner_key"].tolist()
    assert metrics["alloc/select_unseen_frac"] == 0.0


def test_selection_counts_a_duplicate_prompt_once():
    t = make(lambda k: 0.5, rule="uniform", select_pool=2)
    t._aux_batch = lambda: prompts(range(4, 4 + B))  # overlaps the main batch on 4..7
    batch, _, _ = rollout(t, range(B))
    keys = [e["index"] for e in batch.non_tensor_batch["extra_info"]]
    assert len(set(keys)) == B and np.bincount(keys).max() == G
