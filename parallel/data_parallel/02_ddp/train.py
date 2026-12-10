"""02_ddp — the real ``torch.nn.parallel.DistributedDataParallel``.

Same model, same data contract, same global-batch loss normalization as
``01_naive`` — but the gradient synchronization is torch's C++ Reducer.
``torchrun --nproc-per-node 4 train.py --steps 30`` is the primary entry;
``train.py --equivalence`` (or the tests) runs the spawn_dp comparison.

Read this chapter *after* 01_naive: everything you hand-wrote there
(buckets, overlap, the initial broadcast) exists here as a C++ object, and
the knobs below expose it:

- ``bucket_cap_mb`` — DDP's bucket size (see 01 for why buckets exist);
- ``gradient_as_bucket_view`` — gradients *are* the bucket's flat buffer
  views (no per-bucket copy; exactly what our naive ``_foreach_copy_``
  staging does, implemented in C++);
- ``find_unused_parameters`` — the static-graph assumption: DDP prebuilds
  the autograd traversal and expects every parameter to get a gradient;
  unused parameters would hang the allreduce without this flag;
- ``static_graph=True`` — promises the graph never changes, letting DDP
  skip graph re-discovery after step 1 (bucket rebuild in reverse order).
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
import torch.nn.parallel as parallel

from parallel.data_parallel.common import REPO_ROOT
from tests.utils import set_seed

REPO_ROOT  # noqa: F401  (import side effect: repo root on sys.path)


def run_ddp(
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
    bucket_cap_mb: float = 1.0,
    log=None,
) -> list[dict]:
    """DDP training loop; the equivalence contract is the same as 01_naive's:
    per-step loss / grad-norm must match the single-process baseline run at
    ``batch_size = per-rank × world_size`` (tests/test_dp_equivalence.py)."""
    from model.baseline import BaselineConfig, build_everything
    from tests.equivalence import DEFAULT_TEXTS, fixed_batches

    if texts is None:
        texts = DEFAULT_TEXTS
    set_seed(seed)  # DDP re-broadcasts rank 0's params at construction anyway
    cfg = BaselineConfig(size=size, max_length=max_length)
    model, tokenizer, _ds, device, _amp = build_everything(cfg)
    model.train()

    # DDP wraps the *whole* model (each rank holds a full replica); it
    # broadcasts rank 0's state at construction and installs its own
    # autograd hooks → bucketed async allreduce (what 01_naive re-implements).
    ddp = parallel.DistributedDataParallel(
        model,
        bucket_cap_mb=bucket_cap_mb,
        gradient_as_bucket_view=True,   # grads live in the bucket: fewer copies
        static_graph=True,              # tutorial graphs are static; skips re-discovery
    )

    optimizer = optim.AdamW(ddp.parameters(), lr=lr)
    logical_batches = fixed_batches(tokenizer=tokenizer, texts=texts,
                                    batch_size=batch_size * world_size, max_length=max_length)

    records: list[dict] = []
    for step in range(1, steps + 1):
        input_ids, labels = logical_batches[(step - 1) % len(logical_batches)]
        b = input_ids.shape[0] // world_size
        lo, hi = rank * b, (rank + 1) * b
        x, y = input_ids[lo:hi].contiguous(), labels[lo:hi].contiguous()
        global_tokens = int((labels[..., 1:] != -100).sum())

        optimizer.zero_grad(set_to_none=False)
        result = ddp(input_ids=x, labels=y)
        # Same global-batch normalization as 01_naive: the per-rank loss is
        # W·CE_sum(shard)/G; DDP allreduces gradients with SUM and divides by
        # world_size → ∇(CE mean over the global batch).
        ce_sum = torch.nn.functional.cross_entropy(
            result.logits[..., :-1, :].reshape(-1, result.logits.size(-1)).float(),
            y[..., 1:].reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        loss = world_size * ce_sum / global_tokens
        loss.backward()
        # DDP's allreduces already ran (async, overlapped) inside backward;
        # by the time backward returns, gradients are final (it joins).
        grad_norm = torch.nn.utils.clip_grad_norm_(ddp.parameters(), grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        # reported loss: the rank-average of W·CE_sum(shard)/G == the
        # baseline's CE mean over the logical batch (one scalar allreduce).
        loss_global = loss.detach().clone()
        if dist.is_initialized():
            dist.all_reduce(loss_global)
            loss_global /= world_size
        records.append(dict(step=step, loss=float(loss_global), grad_norm=float(grad_norm)))
        if log and (step % 10 == 0 or step == steps):
            log(f"[ddp] step {step}/{steps} loss={records[-1]['loss']:.4f} gnorm={records[-1]['grad_norm']:.4f}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="torchrun DDP chapter")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--size", default="tiny")
    parser.add_argument("--batch-size", type=int, default=2, help="per-rank batch size")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--bucket-cap-mb", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from parallel.data_parallel.common import dp_init, meter_summary, metered_entry

    rank, world_size, backend = dp_init()
    out = metered_entry(
        run_ddp, rank, world_size,
        steps=args.steps, size=args.size, batch_size=args.batch_size,
        max_length=args.max_length, bucket_cap_mb=args.bucket_cap_mb, seed=args.seed,
    )
    if rank == 0:
        print(meter_summary(out["meter"], "ddp"), flush=True)
    dist.barrier()
    dist.destroy_process_group()


def run_metered(rank: int, world_size: int, **kw) -> dict:
    """Metered entry for the tests: ``{"records", "meter"}``."""
    from parallel.data_parallel.common import metered_entry

    return metered_entry(run_ddp, rank, world_size, **kw)


if __name__ == "__main__":
    main()
