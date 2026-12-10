"""Model integrity tests: size presets, forward/backward sanity on CPU.

Pins the exact parameter counts for the three presets in ``model/README.md``
(and upstream naming): tiny ≈13M, small = upstream MiniMind2-Small scale
(30.0M total / 26.7M non-embedding — upstream quotes the non-embedding count
as "26M"), base = minimind-3 scale (63.9M ≈ 64M).
"""

from __future__ import annotations

import math

import pytest
import torch

from model.baseline import MODEL_SIZES
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from tests.utils import set_seed

EXPECTED_PARAMS = {
    "tiny": 13_522_368,   # ~13M, README table
    "small": 30_025_216,  # MiniMind2-Small scale (26M non-embedding)
    "base": 63_912_192,   # minimind-3 scale (~64M)
}


@pytest.mark.parametrize("size", ["tiny", "small", "base"])
def test_param_counts_match_readme_table(size):
    set_seed(0)
    model = MiniMindForCausalLM(MiniMindConfig(**MODEL_SIZES[size]))
    total = sum(p.numel() for p in model.parameters())
    assert total == EXPECTED_PARAMS[size], f"{size}: {total:,} != {EXPECTED_PARAMS[size]:,}"
    # tied embeddings: lm_head.weight IS model.embed_tokens.weight
    assert model.lm_head.weight is model.model.embed_tokens.weight


def test_forward_backward_no_nan_cpu():
    set_seed(42)
    model = MiniMindForCausalLM(MiniMindConfig(**MODEL_SIZES["tiny"]))
    input_ids = torch.randint(3, 6400, (2, 64))
    input_ids[:, 0] = 1  # bos
    labels = input_ids.clone()
    out = model(input_ids, labels=labels)
    assert out.loss is not None and math.isfinite(out.loss.item())
    out.loss.backward()
    for n, p in model.named_parameters():
        assert p.grad is not None, f"no grad for {n}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad in {n}"


def test_loss_on_real_data_step():
    """One real optimizer step on the official dataset (skipped if data absent):
    loss must be finite and the update must actually change parameters."""
    import os

    if not os.path.exists("data/pretrain_t2t_mini.jsonl"):
        pytest.skip("official dataset not downloaded (data/ is gitignored)")
    from torch import optim

    from model.baseline import BaselineConfig, build_everything, train_step
    from tests.utils import set_seed

    cfg = BaselineConfig(size="tiny", data_path="data/pretrain_t2t_mini.jsonl", max_length=128)
    model, tokenizer, dataset, device, amp_dtype = build_everything(cfg)
    if len(dataset) == 0:
        pytest.skip("official dataset not downloaded (data/ is gitignored)")
    set_seed(42)
    optimizer = optim.AdamW(model.parameters(), lr=5e-4)

    input_ids, labels = dataset[0]
    before = model.model.embed_tokens.weight.detach().clone()
    metrics = train_step(model, optimizer, input_ids[None], labels[None], grad_clip=1.0, amp_dtype=amp_dtype)
    after = model.model.embed_tokens.weight.detach()
    assert math.isfinite(metrics["loss"])
    assert not torch.equal(before, after), "optimizer.step() changed nothing"
    assert metrics["grad_norm"] > 0
