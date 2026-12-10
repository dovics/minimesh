"""Pretraining data pipeline for the minimesh baseline.

Semantics mirror the upstream ``dataset/lm_dataset.py::PretrainDataset``
(jingyaogong/minimind @ ``96de892``, see ``VENDORED.md``) — the tokenizer,
the ``{"text": ...}`` JSONL format and the label layout are upstream's —
but the code is written from scratch on purpose:

- the upstream class depends on the heavyweight ``datasets`` library, while a
  pretraining pipeline only needs a transparent ~60-line JSONL reader;
- tutorial code should be readable in one screen and easy to instrument with
  per-chapter metrics (communication volume, memory, pipeline stage traces);
- determinism is a hard requirement here: the sample order must be a pure
  function of ``(file content, seed, epoch, rank, world_size)`` so that every
  parallel chapter (DP/TP/PP/3D) replays byte-identical batches.

Data flow (one sample)::

    {"text": "如何才能摆脱拖延症？…"}
      → tokenizer  (add_special_tokens=False, truncate to max_length-2)
      → [bos] + tokens + [eos]
      → pad with pad_token_id up to max_length
      → input_ids = the padded sequence
      → labels    = input_ids.clone() with every pad position set to -100

The model shifts internally (``logits[:-1]`` vs ``labels[1:]``), so the
labels stay aligned with ``input_ids`` — exactly like upstream.
"""

from __future__ import annotations

import json
from typing import Iterator

import torch
from torch.utils.data import DataLoader, Dataset, Sampler


def iter_text_lines(path) -> Iterator[str]:
    """Yield the ``text`` field of each ``{"text": ...}`` JSONL line, in file order."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield str(json.loads(line)["text"])


class PretrainDataset(Dataset):
    """Next-token-prediction dataset over a ``{"text": ...}`` JSONL file.

    Init scans the file once and remembers each line's *byte offset* (not the
    text itself, so even the full 8.3GB ``pretrain_t2t.jsonl`` costs ~8 bytes
    per line of RAM); tokenization happens lazily in ``__getitem__``. Sample
    ``i`` is always the ``i``-th non-empty line — any replica/rank reading the
    same file sees the identical dataset.
    """

    def __init__(self, data_path, tokenizer, max_length: int = 512):
        super().__init__()
        self.data_path = str(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.offsets: list[int] = []
        with open(self.data_path, "rb") as f:
            for line in f:
                if line.strip():
                    self.offsets.append(f.tell() - len(line))

        # Special ids come from the tokenizer (pad=0, bos=1, eos=2 for the
        # official MiniMind tokenizer); plain ints keep the hot path clean.
        self.bos_id: int = tokenizer.bos_token_id
        self.eos_id: int = tokenizer.eos_token_id
        self.pad_id: int = tokenizer.pad_token_id

    def __len__(self) -> int:
        return len(self.offsets)

    def tokenize(self, text: str) -> list[int]:
        """``text`` → ``[bos] + content_ids + [eos]``, truncated to ``max_length``.

        Public: parallel chapters reuse it to build hand-made fixed batches in
        unit tests without going through the JSONL file.
        """
        content = self.tokenizer(
            text, add_special_tokens=False, max_length=self.max_length - 2, truncation=True
        ).input_ids
        return [self.bos_id] + content + [self.eos_id]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        with open(self.data_path, "rb") as f:
            f.seek(self.offsets[index])
            text = str(json.loads(f.readline())["text"])
        tokens = self.tokenize(text)
        # Right-pad to max_length (uniform batch shape — PP chapters rely on it).
        input_ids = tokens + [self.pad_id] * (self.max_length - len(tokens))
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        # Predict only real content: pad positions get -100 (ignored by CE loss).
        labels = input_ids.clone()
        labels[input_ids == self.pad_id] = -100
        return input_ids, labels


def shard_permutation(n: int, *, seed: int, epoch: int, rank: int, world_size: int) -> list[int]:
    """The single source of data order: ``randperm(n)`` seeded by
    ``(seed, epoch)``, sharded across ranks (rank ``r`` takes every
    ``world_size``-th element — the DistributedSampler pattern).

    Every rank derives the same permutation locally; no communication needed.
    A single-process run (``world_size=1``) replays the same global order.
    """
    assert 0 <= rank < world_size
    g = torch.Generator()
    g.manual_seed(seed * 1_000_003 + epoch)  # per-epoch reshuffle, like upstream
    perm = torch.randperm(n, generator=g).tolist()
    return perm[rank::world_size]


class _ShardSampler(Sampler[int]):
    def __init__(self, indices: list[int]):
        self.indices = indices

    def __iter__(self) -> Iterator[int]:
        yield from self.indices

    def __len__(self) -> int:
        return len(self.indices)


def build_dataloader(
    dataset: PretrainDataset,
    *,
    batch_size: int,
    seed: int,
    rank: int = 0,
    world_size: int = 1,
    epoch: int = 0,
    num_workers: int = 0,
    drop_last: bool = True,
) -> DataLoader:
    """Reproducible loader over ``shard_permutation``; ``drop_last`` keeps the
    step count identical across ranks. Reused unchanged by every parallel
    chapter — only ``rank``/``world_size`` come from the process group.
    """
    indices = shard_permutation(
        len(dataset), seed=seed, epoch=epoch, rank=rank, world_size=world_size
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=_ShardSampler(indices),
        num_workers=num_workers,
        drop_last=drop_last,
    )


def sample_texts(data_path, *, count: int, seed: int, epoch: int = 0) -> list[str]:
    """Deterministically pick ``count`` raw texts using the same permutation
    formula (rank 0 / world_size 1). Lets ``tests/`` build identical fixed
    batches for two implementations without any temporary JSONL file.
    """
    lines = list(iter_text_lines(data_path))
    indices = shard_permutation(len(lines), seed=seed, epoch=epoch, rank=0, world_size=1)
    return [lines[i] for i in indices[:count]]
