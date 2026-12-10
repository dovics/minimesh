"""Data-parallel chapters' fixed-seed numerical-equivalence tests.

The AGENTS.md hard rule, enforced for every DP mode: with a fixed seed, the
per-step loss / grad-norm sequence of each parallel implementation must match
the single-process baseline (``tests/equivalence.py::run_baseline``).

- naive DP / DDP / in-house ZeRO-1: fp32-strict (``compare_runs``);
- FSDP2: two-tier — loss at fp32-strict, grad-norm within a labeled 1e-3
  relative budget (FSDP2's internal pre/post-divide changes the reduction
  order; a real deviation is orders of magnitude larger).

All four run on gloo/CPU via ``common.spawn_dp`` (one subprocess per rank —
the torchrun mental model without a torchrun dependency in pytest).
"""

from __future__ import annotations

import pytest

from parallel.data_parallel.common import load_chapter, spawn_dp
from tests.equivalence import DEFAULT_TEXTS, RunRecord, StepRecord, compare_runs, run_baseline

STEPS = 3
SEED = 42
WORLD_SIZE = 2
MAX_LENGTH = 128
# per-rank batch 2 × 2 ranks = the baseline's logical batch of 4
PER_RANK_BATCH = 2

# each chapter: (rel path, module name, entry name, spawn port)
CHAPTERS = {
    "naive": ("parallel/data_parallel/01_naive/naive_dp.py", "dp_ch01_naive_dp", "run_naive_dp", 29601),
    "ddp": ("parallel/data_parallel/02_ddp/train.py", "dp_ch02_ddp_train", "run_ddp", 29602),
    "zero1": ("parallel/data_parallel/03_zero1/train.py", "dp_ch03_zero1_train", "run_zero1", 29603),
    "fsdp": ("parallel/data_parallel/04_fsdp/train.py", "dp_ch04_fsdp_train", "run_fsdp", 29604),
}


def _baseline() -> RunRecord:
    return run_baseline(steps=STEPS, seed=SEED, texts=DEFAULT_TEXTS,
                        batch_size=PER_RANK_BATCH * WORLD_SIZE, max_length=MAX_LENGTH, capture=False)


def _run_chapter(name: str) -> list[dict]:
    rel, mod, entry, port = CHAPTERS[name]
    res = spawn_dp(rel, mod, entry, world_size=WORLD_SIZE, port=port,
                   entry_kwargs=dict(steps=STEPS, batch_size=PER_RANK_BATCH,
                                     max_length=MAX_LENGTH, seed=SEED))
    assert res[0] == res[1], "ranks disagree — replication broken"
    return res[0]


@pytest.mark.parametrize("mode", ["naive", "ddp", "zero1"])
def test_dp_equivalence_fp32_strict(mode):
    """naive DP / DDP / ZeRO-1: loss + grad-norm match the baseline exactly."""
    base = _baseline()
    records = _run_chapter(mode)
    mine = RunRecord(name=f"{mode}-{WORLD_SIZE}r",
                     steps=[StepRecord(step=r["step"], loss=r["loss"], grad_norm=r["grad_norm"]) for r in records],
                     seed=SEED)
    compare_runs(base, mine, capture=False)


def test_fsdp_equivalence_two_tier():
    """FSDP2: loss at fp32-strict; gnorm within the labeled reduction-order
    budget (see parallel/data_parallel/04_fsdp — the delta comes from
    FSDP2's internal pre/post-divide inside its reduce-scatter)."""
    base = _baseline()
    records = _run_chapter("fsdp")
    max_dloss = max(abs(a.loss - b["loss"]) for a, b in zip(base.steps, records))
    max_dgnorm = max(abs(a.grad_norm - b["grad_norm"]) / max(abs(a.grad_norm), 1e-9)
                     for a, b in zip(base.steps, records))
    assert max_dloss <= 1e-5 + 1e-5 * max(abs(s.loss) for s in base.steps), \
        f"FSDP2 loss deviated beyond fp32-strict: {max_dloss:.3e}"
    assert max_dgnorm <= 1e-3, f"FSDP2 grad-norm reduction-order delta too large: {max_dgnorm:.3e}"
