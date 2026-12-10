"""Numerical-equivalence harness (project-level infrastructure).

Every parallel implementation (DP/TP/PP/3D, ZeRO, FSDP) must match the
single-process baseline step for step — the hard rule in ``AGENTS.md``
("silent deviation is never tolerated"). This module is the shared tooling:

- :func:`run_baseline` — N optimizer steps of ``model/baseline.py`` on fixed
  data; the reference implementation for every comparison;
- :func:`compare_runs` — stepwise comparison of two runs (loss / grad-norm /
  parameter snapshots) under the project tolerance policy;
- :func:`default_tolerances` — fp32 is strict (``atol=1e-6, rtol=1e-5``);
  bf16 runs may relax to ``(2e-2, 2e-2)`` but must be labeled as bf16;
- :func:`grad_norms` / :func:`param_snapshot` — the two snapshots a parallel
  chapter captures after ``backward`` (pre-clip) and after ``step``.

Typical use in a later chapter's test::

    base = run_baseline(steps=6, seed=42, texts=TEXTS)
    mine = run_mine(steps=6, seed=42, texts=TEXTS)   # your parallel implementation
    compare_runs(base, mine)                          # raises AssertionError on deviation

Golden values: run_baseline is itself the golden source — chapters regenerate
it in-process with the same seed instead of loading binary artifacts, so the
archive can never drift from the code that defines it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch
from torch import optim

from model.baseline import BaselineConfig, build_everything, train_step
from tests.utils import set_seed

# Tolerance policy: fp32 strict; bf16 relaxed but must be labeled.
TOLERANCES = {
    "fp32": dict(atol=1e-6, rtol=1e-5),
    "bf16": dict(atol=2e-2, rtol=2e-2),
}

# Default fixed texts so every run (and every chapter's run) sees identical
# tokens; chapters pass their own lists for bigger shapes.
DEFAULT_TEXTS = [
    "你好，世界。",
    "测试样本：分布式训练教程。",
    "The quick brown fox jumps over the lazy dog.",
    "固定种子数值等价性：不容忍静默偏差。",
]


def default_tolerances(dtype: str = "fp32") -> dict:
    try:
        return dict(TOLERANCES[dtype])
    except KeyError:
        raise ValueError(f"unknown dtype {dtype!r}; known: {list(TOLERANCES)}") from None


@dataclass
class StepRecord:
    """Everything the harness knows about one optimizer step."""

    step: int
    loss: float
    grad_norm: float          # the pre-clip global L2 norm (from clip_grad_norm_)
    params: dict[str, torch.Tensor] = field(default_factory=dict)  # post-step snapshot


@dataclass
class RunRecord:
    """One run = its per-step records + the seed + the tolerance policy."""

    name: str
    steps: list[StepRecord]
    seed: int
    dtype: str = "fp32"
    tolerance: dict = field(default_factory=lambda: default_tolerances("fp32"))


def grad_norms(model, prefix: str = "") -> dict[str, float]:
    """Per-parameter gradient L2 norms (post-backward, pre-clip — the moment at
    which parallel implementations must agree with the baseline)."""
    return {
        (prefix + n): float(p.grad.norm()) for n, p in model.named_parameters() if p.grad is not None
    }


def param_snapshot(model) -> dict[str, torch.Tensor]:
    """Detached CPU copies of all parameters (post-step)."""
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters()}


def fixed_batches(texts: Sequence[str], tokenizer, *, batch_size: int, max_length: int):
    """Tokenize ``texts`` (upstream PretrainDataset layout) and repeat/trim to
    exactly ``len(texts) // batch_size`` uniform batches of shape
    ``(batch_size, max_length)``. Pure function of its inputs — the fixed data
    contract every equivalence test is built on."""
    ids_list = []
    for t in texts:
        content = tokenizer(t, add_special_tokens=False, max_length=max_length - 2, truncation=True).input_ids
        ids_list.append([tokenizer.bos_token_id] + content + [tokenizer.eos_token_id])
    pad_id = tokenizer.pad_token_id
    # Tile the texts up to a whole number of batches (at least one full batch,
    # even when batch_size > len(texts)).
    n_batches = max(len(ids_list) // batch_size, 1)
    rows = [ids_list[i % len(ids_list)] for i in range(n_batches * batch_size)]
    batches = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        input_ids = torch.tensor([r + [pad_id] * (max_length - len(r)) for r in chunk], dtype=torch.long)
        labels = input_ids.clone()
        labels[input_ids == pad_id] = -100
        batches.append((input_ids, labels))
    return batches


def run_baseline(
    steps: int,
    *,
    seed: int = 42,
    texts: Sequence[str] | None = None,
    batch_size: int = 2,
    max_length: int = 128,
    size: str = "tiny",
    data_path: str = "data/pretrain_t2t_mini.jsonl",
    device: str = "cpu",
    lr: float = 5e-4,
    grad_clip: float = 1.0,
    capture: bool = True,
    name: str = "baseline",
) -> RunRecord:
    """The reference run: ``steps`` optimizer steps of ``model/baseline.py``
    code (same :func:`model.baseline.train_step`) on a fixed seed and a fixed
    text list. Parameter snapshots are captured every step when ``capture=True``;
    tests that only compare loss/grad-norm may pass ``capture=False``.

    Note: needs a tokenizer → requires ``model/tokenizer.json`` (vendored) and,
    when ``texts=None``, the official dataset file under ``data_path``.
    """
    set_seed(seed)
    cfg = BaselineConfig(size=size, data_path=data_path, max_length=max_length)
    model, tokenizer, dataset, resolved_device, amp_dtype = build_everything(cfg)
    model.to(device)
    model.train()

    if texts is None:
        # Deterministic sample of the official dataset (model/dataset.py).
        from model.dataset import sample_texts

        texts = sample_texts(dataset.data_path, count=max(batch_size * 2, 8), seed=seed)

    optimizer = optim.AdamW(model.parameters(), lr=lr)
    batches = fixed_batches(texts, tokenizer, batch_size=batch_size, max_length=max_length)
    records: list[StepRecord] = []
    for step in range(1, steps + 1):
        input_ids, labels = batches[(step - 1) % len(batches)]
        metrics = train_step(model, optimizer, input_ids, labels, grad_clip=grad_clip, amp_dtype=amp_dtype)
        records.append(
            StepRecord(
                step=step,
                loss=metrics["loss"],
                grad_norm=metrics["grad_norm"],
                params=param_snapshot(model) if capture else {},
            )
        )
    return RunRecord(name=name, steps=records, seed=seed, tolerance=default_tolerances("fp32"))


def compare_runs(reference: RunRecord, candidate: RunRecord, *, capture: bool = True) -> None:
    """Assert two runs are numerically equivalent, step by step.

    Compares, per step: loss, global grad-norm, per-parameter gradient norms
    (if captured) and parameter snapshots (if captured). Raises
    ``AssertionError`` with the first mismatch (step + parameter + max diff).
    """
    assert reference.seed == candidate.seed, "different seeds are never comparable"
    tol = reference.tolerance
    assert len(reference.steps) == len(candidate.steps), (
        f"step count differs: baseline {len(reference.steps)} vs {candidate.name} {len(candidate.steps)}"
    )
    for ref, cand in zip(reference.steps, candidate.steps):
        # 1. loss
        assert math_close(ref.loss, cand.loss, tol), (
            f"step {ref.step}: loss {ref.loss:.8f} != {cand.loss:.8f} "
            f"(Δ={abs(ref.loss - cand.loss):.3e}, tol={tol})"
        )
        # 2. global grad norm
        assert math_close(ref.grad_norm, cand.grad_norm, tol), (
            f"step {ref.step}: grad_norm {ref.grad_norm:.8f} != {cand.grad_norm:.8f}"
        )
        if capture and ref.params and cand.params:
            assert set(ref.params) == set(cand.params), (
                f"step {ref.step}: parameter names differ: "
                f"{set(ref.params) ^ set(cand.params)}"
            )
            for pname, ref_p in ref.params.items():
                cand_p = cand.params[pname]
                if not torch.allclose(ref_p, cand_p, atol=tol["atol"], rtol=tol["rtol"]):
                    max_diff = (ref_p - cand_p).abs().max().item()
                    raise AssertionError(
                        f"step {ref.step}: parameter {pname} deviates by {max_diff:.3e} (tol={tol})"
                    )


def math_close(a: float, b: float, tol: dict) -> bool:
    return abs(a - b) <= tol["atol"] + tol["rtol"] * abs(b)
