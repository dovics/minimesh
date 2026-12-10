"""04_fsdp — the production version of what 03_zero1 hand-wrote.

PyTorch's FSDP2 (``torch.distributed.fsdp.fully_shard``, the DTensor-based
rewrite) is a ZeRO-3 implementation: parameters *and* gradients *and*
optimizer states are sharded; unsharded parameters are all-gathered just
before each module's forward/backward and resharded right after (so peak
memory holds one layer's worth of unsharded params + activations, not the
whole model).

This chapter wraps the same vendored MiniMind in FSDP2 — ``fully_shard`` on
every transformer block plus the root (embedding/head stay sharded with the
root) — and runs the identical loop/loss contract as the other chapters.
Reading order: 01 (mechanism) → 03 (sharded optimizer, hand-written) → this
(same ideas, production: async copy-in/copy-out, prefetching, DTensor).

Per-block wrapping is *the* design point FSDP2 adds over naive ZeRO: the
communication granularity becomes the block, so all-gathers overlap with
compute layer-by-layer instead of happening once per step.

gloo/CPU note: FSDP2 works on gloo (verified torch 2.15) — communication
primitives are backend-agnostic; only symmetric-memory fast paths need NCCL.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# torchrun executes this file by path — make the repo root importable first.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from torch import optim

import torch.distributed as dist

from parallel.data_parallel.common import (
    REPO_ROOT,
)
from tests.utils import set_seed

REPO_ROOT  # noqa: F401  (import side effect: repo root already on sys.path)


def run_fsdp(
    *,
    rank: int,
    world_size: int,
    steps: int,
    seed: int = 42,
    texts: list[str] | None = None,
    batch_size: int = 2,
    max_length: int = 128,
    size: str = "tiny",
    lr: float = 5e-4,
    grad_clip: float = 1.0,
    reshard_after_forward: bool = True,
    log=None,
) -> list[dict]:
    """FSDP2 training loop (same equivalence contract as 01–03).

    One subtlety the hand-written chapters sidestep: with tied embeddings
    (MiniMind ties ``lm_head`` to ``embed_tokens``) the shared parameter
    would be all-gathered twice per step and FSDP2 would reject the backward
    with an fp32-meta error; wrapping blocks only, with the root holding the
    tied pair, keeps the tie in one FSDP group.
    """
    from model.baseline import BaselineConfig, build_everything
    from tests.equivalence import DEFAULT_TEXTS, fixed_batches
    from torch.distributed.fsdp import fully_shard

    if texts is None:
        texts = DEFAULT_TEXTS
    set_seed(seed)
    cfg = BaselineConfig(size=size, max_length=max_length)
    model, tokenizer, _ds, device, _amp = build_everything(cfg)
    model.train()

    for block in model.model.layers:
        fully_shard(block, reshard_after_forward=reshard_after_forward)
    fully_shard(model, reshard_after_forward=False)  # root: embed/norm/lm_head

    optimizer = optim.AdamW(model.parameters(), lr=lr)
    logical_batches = fixed_batches(tokenizer=tokenizer, texts=texts,
                                    batch_size=batch_size * world_size, max_length=max_length)

    records: list[dict] = []
    for step in range(1, steps + 1):
        input_ids, labels = logical_batches[(step - 1) % len(logical_batches)]
        b = input_ids.shape[0] // world_size
        lo, hi = rank * b, (rank + 1) * b
        x, y = input_ids[lo:hi].contiguous(), labels[lo:hi].contiguous()
        global_tokens = int((labels[..., 1:] != -100).sum())

        result = model(input_ids=x, labels=y)
        ce_sum = torch.nn.functional.cross_entropy(
            result.logits[..., :-1, :].reshape(-1, result.logits.size(-1)).float(),
            y[..., 1:].reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        loss = world_size * ce_sum / global_tokens
        loss.backward()

        # FSDP2 reduces gradients to fp32 sharded fragments inside backward
        # (all-gather on forward, reduce-scatter on backward — ZeRO-3).
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        loss_global = loss.detach().clone()
        if dist.is_initialized():
            dist.all_reduce(loss_global)
            loss_global /= world_size
        records.append(dict(step=step, loss=float(loss_global), grad_norm=float(grad_norm)))
        if log and (step % 10 == 0 or step == steps):
            log(f"[fsdp] step {step}/{steps} loss={records[-1]['loss']:.4f} gnorm={records[-1]['grad_norm']:.4f}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="FSDP2 (fully_shard) chapter")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--size", default="tiny")
    parser.add_argument("--batch-size", type=int, default=2, help="per-rank batch size")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-reshard", action="store_true",
                        help="keep params unsharded after forward (less comm, more memory)")
    args = parser.parse_args()

    import os

    if not dist.is_initialized():
        dist.init_process_group("gloo", rank=int(os.environ["RANK"]),
                                world_size=int(os.environ["WORLD_SIZE"]), init_method="env://")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    out = run_metered(rank=rank, world_size=world_size, steps=args.steps, size=args.size,
                      batch_size=args.batch_size, max_length=args.max_length, seed=args.seed,
                      reshard_after_forward=not args.no_reshard)
    if rank == 0:
        from parallel.data_parallel.common import meter_summary

        print(meter_summary(out["meter"], "fsdp2"), flush=True)
    dist.barrier()
    dist.destroy_process_group()


def run_metered(rank: int, world_size: int, **kw) -> dict:
    """Metered entry for the tests: ``{"records", "meter"}``."""
    from parallel.data_parallel.common import metered_entry

    return metered_entry(run_fsdp, rank, world_size, **kw)


if __name__ == "__main__":
    main()
