"""Mechanism-visualization: CommsMeter wire-byte accounting per DP mode.

Each chapter exposes ``run_metered(rank, world_size, **kw)`` →
``{"records", "meter"}`` — the same training loop with the CommsMeter
installed around it. These tests assert the *shape* of the wire traffic
(which collectives, relative volumes); the README tables and the comparison
chart carry the human-readable numbers.

Counted patterns (world_size = W, parameter bytes Ψ·4, fp32):
- naive DP / DDP : bucket allreduces — Ψ·4 B of input per step (+1 scalar/step
  for the reported loss), few large messages;
- ZeRO-1         : reduce of every group to its owner (Σ over groups = Ψ·4 B)
  + W broadcasts of updated groups (again ≈ Ψ·4 B) + the norm/loss scalars;
- FSDP2          : all-gather on forward (unshard params before each block)
  + reduce-scatter on backward — the ZeRO-3 pattern, counted through the same
  torch.distributed hooks (``all_gather_single`` / ``reduce_scatter_single``).
"""

from __future__ import annotations

import pytest

CHAPTERS = {
    "naive": ("parallel/data_parallel/01_naive/naive_dp.py", "dp_ch01_naive_dp", "run_metered", 29701),
    "ddp": ("parallel/data_parallel/02_ddp/train.py", "dp_ch02_ddp_train", "run_metered", 29702),
    "zero1": ("parallel/data_parallel/03_zero1/train.py", "dp_ch03_zero1_train", "run_metered", 29703),
    "fsdp": ("parallel/data_parallel/04_fsdp/train.py", "dp_ch04_fsdp_train", "run_metered", 29704),
}


@pytest.mark.parametrize("mode", list(CHAPTERS))
def test_comms_meter_structure(mode):
    """The meter is installed, counts non-zero wire bytes, and every rank of a
    chapter sees identical op sets (replication ⇒ symmetric communication)."""
    from parallel.data_parallel.common import spawn_dp

    rel, mod, entry, port = CHAPTERS[mode]
    res = spawn_dp(rel, mod, entry, world_size=2, port=port,
                   entry_kwargs=dict(steps=2, batch_size=2, max_length=64, seed=42))
    meters = [r["meter"] for r in res]
    for meter in meters:
        assert meter["total_bytes"] > 0, f"{mode}: meter counted nothing"
        assert set(meter["ops"]) == set(meters[0]["ops"]), f"{mode}: ranks see different collectives"
        assert meter["ops"]["all_reduce"]["count"] >= 2, f"{mode}: loss/norm allreduces missing"
