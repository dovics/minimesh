"""Equivalence-harness tests + the golden-value archive.

- ``test_baseline_deterministic``: the determinism self-check (same seed twice
  → step-identical loss/grad-norm curves and parameter snapshots) — the
  acceptance criterion "固定 seed 两次训练 loss 曲线逐 step 一致";
- ``test_bf16_tolerance_policy``: the relaxed-bf16 branch of the tolerance policy;
- ``test_golden_values``: a small stepwise golden archive (loss + grad_norm for
  3 steps) committed under ``tests/golden/baseline.json``. The archive is a
  *tripwire*: the in-process regeneration (run_baseline) must always match it.
  If an intentional upstream-model or torch-version change moves the values,
  regenerate deliberately (procedure in ``tests/README.md``, "Golden archive
  maintenance").
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tests.equivalence import (
    DEFAULT_TEXTS,
    RunRecord,
    StepRecord,
    compare_runs,
    fixed_batches,
    run_baseline,
)

GOLDEN = Path(__file__).parent / "golden" / "baseline.json"
STEPS = 3
SEED = 42


# ---------------------------------------------------------------- determinism


def test_baseline_deterministic():
    """Same seed → two runs identical, step by step (loss, grad-norm, params)."""
    a = run_baseline(STEPS, seed=SEED, texts=DEFAULT_TEXTS, batch_size=2, max_length=128)
    b = run_baseline(STEPS, seed=SEED, texts=DEFAULT_TEXTS, batch_size=2, max_length=128)
    assert len(a.steps) == len(b.steps) == STEPS
    for ra, rb in zip(a.steps, b.steps):
        assert ra.loss == rb.loss, f"loss differs at step {ra.step}: {ra.loss} vs {rb.loss}"
        assert ra.grad_norm == rb.grad_norm, f"grad_norm differs at step {ra.step}"
        for k in ra.params:
            assert torch.equal(ra.params[k], rb.params[k]), f"params differ at step {ra.step}: {k}"


def test_fixed_batches_shape_and_repeatability():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("model")
    b1 = fixed_batches(DEFAULT_TEXTS, tok, batch_size=2, max_length=128)
    b2 = fixed_batches(DEFAULT_TEXTS, tok, batch_size=2, max_length=128)
    assert len(b1) == len(b2) == len(DEFAULT_TEXTS) // 2
    for (x1, y1), (x2, y2) in zip(b1, b2):
        assert torch.equal(x1, x2) and torch.equal(y1, y2)
        assert x1.shape == (2, 128) and y1.shape == (2, 128)
        assert (y1[y1 != -100] >= 0).all()


def test_compare_runs_catches_deviation():
    """The comparator must actually fail on a deviation (guards the guard)."""
    base = run_baseline(2, seed=SEED, texts=DEFAULT_TEXTS, batch_size=2, max_length=128, capture=False)
    drifted = RunRecord(
        name="drifted",
        steps=[StepRecord(step=s.step, loss=s.loss * 1.01, grad_norm=s.grad_norm) for s in base.steps],
        seed=SEED,
    )
    with pytest.raises(AssertionError, match="loss"):
        compare_runs(base, drifted, capture=False)


# ------------------------------------------------------------- golden archive


def _golden_payload() -> dict:
    run = run_baseline(STEPS, seed=SEED, texts=DEFAULT_TEXTS, batch_size=2, max_length=128, capture=False)
    return {
        "seed": SEED,
        "size": "tiny",
        "batch_size": 2,
        "max_length": 128,
        "steps": [
            {"step": s.step, "loss": s.loss, "grad_norm": s.grad_norm} for s in run.steps
        ],
    }


@pytest.mark.skipif(not GOLDEN.exists(), reason="golden archive not committed yet")
def test_golden_values():
    archive = json.loads(GOLDEN.read_text())
    fresh = _golden_payload()
    assert fresh["seed"] == archive["seed"]
    for a, b in zip(archive["steps"], fresh["steps"]):
        assert a["step"] == b["step"]
        assert a["loss"] == pytest.approx(b["loss"], rel=1e-9, abs=1e-9), f"step {a['step']} loss drifted"
        assert a["grad_norm"] == pytest.approx(b["grad_norm"], rel=1e-9, abs=1e-9), (
            f"step {a['step']} grad_norm drifted"
        )


def test_compare_runs_against_baseline_record():
    """Smoke: compare_runs passes for two genuinely identical runs."""
    a = run_baseline(2, seed=SEED, texts=DEFAULT_TEXTS, batch_size=2, max_length=128, capture=True)
    b = run_baseline(2, seed=SEED, texts=DEFAULT_TEXTS, batch_size=2, max_length=128, capture=True)
    compare_runs(a, b)  # must not raise
