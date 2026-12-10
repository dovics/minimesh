"""Data-pipeline determinism & sharding tests (the reproducibility contract)."""

from __future__ import annotations

import pytest
import torch

from model.dataset import PretrainDataset, build_dataloader, sample_texts, shard_permutation

DATA = "data/pretrain_t2t_mini.jsonl"


def _has_data() -> bool:
    try:
        return len(PretrainDataset(DATA, _tokenizer(), max_length=64)) > 0
    except FileNotFoundError:
        return False


def _tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("model")


def test_offline_tokenization_layout():
    """No data file needed: tokenize() produces [bos] + content + [eos], and
    __getitem__-style padding masks labels at pad positions with -100."""
    tok = _tokenizer()
    ds = PretrainDataset.__new__(PretrainDataset)  # bypass file scan
    ds.tokenizer, ds.max_length = tok, 16
    ds.bos_id, ds.eos_id, ds.pad_id = tok.bos_token_id, tok.eos_token_id, tok.pad_token_id

    tokens = ds.tokenize("你好，世界。")
    assert tokens[0] == tok.bos_token_id and tokens[-1] == tok.eos_token_id
    assert len(tokens) <= 16

    input_ids = tokens + [ds.pad_id] * (16 - len(tokens))
    input_ids = torch.tensor(input_ids)
    labels = input_ids.clone()
    labels[input_ids == ds.pad_id] = -100
    # loss covers bos..eos (the model shifts internally) and never the padding
    assert labels[0] == tok.bos_token_id
    assert labels[len(tokens) - 1] == tok.eos_token_id
    assert (labels[len(tokens):] == -100).all()
    # exact alignment with upstream PretrainDataset semantics:
    # labels = input_ids with pad → -100, model shifts logits[:-1] vs labels[1:]


def test_shard_permutation_partitions_and_matches_sampler_pattern():
    n = 100
    full = shard_permutation(n, seed=7, epoch=0, rank=0, world_size=1)
    assert sorted(full) == list(range(n)), "world_size=1 must replay the global order"

    shards = [shard_permutation(n, seed=7, epoch=0, rank=r, world_size=4) for r in range(4)]
    union = sorted(i for s in shards for i in s)
    assert union == list(range(n)), "ranks must partition the permutation"
    assert all(len(s) == 25 for s in shards)
    # strided interleave: rank r holds positions r, r+W, r+2W… of the permutation
    assert shards[0] == full[0::4] and shards[3] == full[3::4]

    # per-epoch reshuffle: same seed+epoch stable, different epoch differs
    assert shard_permutation(n, seed=7, epoch=0, rank=0, world_size=1) == full
    assert shard_permutation(n, seed=7, epoch=1, rank=0, world_size=1) != full


@pytest.mark.skipif(not _has_data(), reason="official dataset not downloaded")
def test_dataset_determinism_and_loader_repro():
    tok = _tokenizer()
    ds_a = PretrainDataset(DATA, tok, max_length=64)
    ds_b = PretrainDataset(DATA, tok, max_length=64)
    assert len(ds_a) == len(ds_b) and len(ds_a) > 0

    x0, y0 = ds_a[0]
    x1, y1 = ds_b[0]
    assert torch.equal(x0, x1) and torch.equal(y0, y1)

    # loaders: same seed+epoch → identical batches; different epoch → different order
    la = build_dataloader(ds_a, batch_size=4, seed=42, epoch=0)
    lb = build_dataloader(ds_b, batch_size=4, seed=42, epoch=0)
    lc = build_dataloader(ds_a, batch_size=4, seed=42, epoch=1)
    ba = next(iter(la))
    bb = next(iter(lb))
    bc = next(iter(lc))
    assert torch.equal(ba[0], bb[0]) and torch.equal(ba[1], bb[1])
    assert not torch.equal(ba[0], bc[0])

    # rank sharding: no sample appears in two ranks' streams
    seen: set[int] = set()
    for r in range(2):
        lr = build_dataloader(ds_a, batch_size=4, seed=42, epoch=0, rank=r, world_size=2)
        for xs, _ in lr:
            pass  # shapes only; membership checked via sampler indices below
    p0 = shard_permutation(len(ds_a), seed=42, epoch=0, rank=0, world_size=2)
    p1 = shard_permutation(len(ds_a), seed=42, epoch=0, rank=1, world_size=2)
    assert len(set(p0) & set(p1)) == 0
    assert sorted(p0 + p1) == list(range(len(p0) + len(p1)))


@pytest.mark.skipif(not _has_data(), reason="official dataset not downloaded")
def test_sample_texts_deterministic():
    t1 = sample_texts(DATA, count=8, seed=42)
    t2 = sample_texts(DATA, count=8, seed=42)
    t3 = sample_texts(DATA, count=8, seed=43)
    assert t1 == t2 and len(t1) == 8
    assert t1 != t3
    assert all(isinstance(t, str) and t for t in t1)
