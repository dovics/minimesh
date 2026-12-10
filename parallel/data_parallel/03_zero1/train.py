"""03_zero1 — in-house ZeRO-1: optimizer-state sharding across ranks.

What changes vs DDP (``02_ddp``): every rank keeps the **full model and full
gradients** in DDP; ZeRO-1 removes the third memory term — the *optimizer
states* (AdamW's exp_avg / exp_avg_sq, 2× fp32 params) — by sharding them
across ranks. The ZeRO paper's partitioned-state table:

|                | DP  memory | communication per step |
|----------------|-----------|------------------------|
| DDP            | Ψ + Ψ + 2Ψ (params+grads+Adam) | 2·(W-1)/W·Ψ (allreduce) |
| **ZeRO-1**     | Ψ + Ψ + **2Ψ/W**               | (W-1)/W·Ψ (reduce-scatter grads) + (W-1)/W·Ψ (all-gather updated params) |

This chapter implements those two primitives by hand:

1. **partition** — parameters are split into ``world_size`` contiguous groups
   (complete parameters, greedy byte balance); group ``r`` is owned by rank
   ``r``, which is the only rank holding AdamW state for it;
2. **reduce-scatter gradients** — after backward, each group's flat gradient
   is reduced *to its owner only* (``dist.reduce(dst=owner)``; a real system
   issues one ``reduce_scatter_tensor`` over the whole flat buffer — same
   wire volume, we keep the group loop because groups are parameter-aligned);
3. **owner-only update** — the owner clips with the *global* grad norm
   (local sq-norms are allreduced first — a nice ZeRO subtlety: even the
   norm needs a collective) and runs AdamW on its group only;
4. **all-gather parameters** — owners broadcast their updated group so every
   rank starts the next step with identical full weights.

Equivalence: the owner's AdamW update is bit-identical to the baseline's
(same ``torch.optim.AdamW`` on the same gradient), the global-norm clip is
reproduced exactly, so the step-for-step contract still holds — see
``tests/test_dp_equivalence.py``.

ZeRO-2/3 (documented here, not implemented): ZeRO-2 also partitions
*gradients* (only the owner keeps them after reduce-scatter) and drops the
all-gather to broadcast; ZeRO-3 partitions *parameters* too and all-gathers
them layer-by-layer on each forward — that is exactly what FSDP
(``04_fsdp``) implements in production quality.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# torchrun executes this file by path — make the repo root importable first.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import json
from pathlib import Path

import torch
from torch import optim

import torch.distributed as dist

from parallel.data_parallel.common import (
    REPO_ROOT,
)
from tests.utils import set_seed

REPO_ROOT  # noqa: F401  (import side effect: repo root already on sys.path)


# ------------------------------------------------------------- partitioning --


def partition_params(params: list[torch.nn.Parameter], world_size: int) -> list[list[int]]:
    """Contiguous, byte-balanced groups of *complete* parameters.

    Returns ``world_size`` lists of indices into ``params``. Group ``r`` is
    rank ``r``'s optimizer shard. Complete parameters (never split mid-tensor)
    keep the implementation readable; real systems cut the flat buffer anywhere
    and remember per-shard views.
    """
    total = sum(p.numel() * p.element_size() for p in params)
    target = total / world_size
    groups: list[list[int]] = [[] for _ in range(world_size)]
    cur, acc = 0, 0
    for i, p in enumerate(params):
        nbytes = p.numel() * p.element_size()
        # start a new group when the current one exceeds its share
        # (and it is not the last group, which takes the remainder)
        if cur >= world_size - 1:
            groups[-1].append(i)
            continue
        if acc + nbytes > target * (cur + 1) and groups[cur]:
            cur += 1
        groups[cur].append(i)
        acc += nbytes
    return [g for g in groups if g]


class ZeRO1ShardedOptimizer:
    """The whole chapter in one class: sharded AdamW + the two primitives."""

    def __init__(self, model: torch.nn.Module, *, lr: float, world_size: int, rank: int):
        self.model = model
        self.world_size = world_size
        self.rank = rank
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.groups = partition_params(self.params, world_size)
        # my shard: real AdamW on my group only (2Ψ/W optimizer memory)
        my_idx = self.groups[rank]
        self.my_params = [self.params[i] for i in my_idx]
        self.optimizer = optim.AdamW(self.my_params, lr=lr)
        self._broadcast_parameters()

    # -- identical start ------------------------------------------------------
    def _broadcast_parameters(self) -> None:
        for tensor in self.model.state_dict().values():
            dist.broadcast(tensor, src=0)

    # -- primitive 1: reduce-scatter gradients ---------------------------------
    def reduce_scatter_grads(self) -> None:
        """Each group's flat gradient is reduced to its owner (rank = group id).

        The reduce is a pure SUM of the per-rank gradients W·∇CE_sum(shard)/G;
        dividing by ``world_size`` here reproduces the baseline gradient
        ∇CE_mean(global batch) — the divide DDP does inside its allreduce."""
        for owner, idxs in enumerate(self.groups):
            group_params = [self.params[i] for i in idxs]
            flat = torch.cat([p.grad.detach().reshape(-1) for p in group_params])
            dist.reduce(flat, dst=owner)  # SUM arrives only at `owner`
            if owner == self.rank:
                flat.div_(self.world_size)  # SUM → mean (the W· ... normalization)
                # write the reduced gradient back into my shard's .grad
                torch._foreach_copy_([p.grad.view(-1) for p in group_params], list(flat.split([p.numel() for p in group_params])))

    # -- global grad norm without full gradients -------------------------------
    def global_grad_norm(self) -> torch.Tensor:
        """The *pre-clip global L2 norm* over all parameters — the same number
        ``torch.nn.utils.clip_grad_norm_`` reports in the baseline.

        torch computes per-tensor norms (``_foreach_norm``) and reduces them
        with one ``vector_norm``; we reproduce that grouping on the shard and
        combine groups with one allreduce of Σ‖g‖² — same value, same order
        of magnitude of rounding."""
        local_sq = torch.zeros(1, dtype=torch.float32)
        my_grads = [p.grad.detach() for p in self.my_params if p.grad is not None]
        if my_grads:
            norms = torch._foreach_norm(my_grads)  # per-tensor, as torch does
            local_sq += torch.linalg.vector_norm(torch.stack(norms), ord=2) ** 2
        dist.all_reduce(local_sq)
        return local_sq.sqrt()

    # -- primitive 2: all-gather updated parameters -----------------------------
    def step_and_allgather(self, grad_norm: torch.Tensor, grad_clip: float) -> None:
        """Owner: clip with the global norm + AdamW on my group; then every
        group is broadcast so all ranks hold identical weights again."""
        # clip MY shard exactly like torch.nn.utils.clip_grad_norm_ does
        clip_coef = grad_clip / (grad_norm + 1e-6)
        if clip_coef < 1:
            for p in self.my_params:
                if p.grad is not None:
                    p.grad.detach().mul_(clip_coef)
        self.optimizer.step()
        # all-gather: every group's owner broadcasts its (updated) parameters
        for owner, idxs in enumerate(self.groups):
            group_params = [self.params[i] for i in idxs]
            for p in group_params:
                dist.broadcast(p.data, src=owner)

    def zero_grad(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        for p in self.params:
            p.grad = None


# ------------------------------------------------------------------ the loop --


def run_zero1(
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
    log=None,
) -> list[dict]:
    """ZeRO-1 training loop. Same data/loss contract as 01/02 — only the
    optimizer state is sharded, so the equivalence contract still holds."""
    from model.baseline import BaselineConfig, build_everything
    from tests.equivalence import DEFAULT_TEXTS, fixed_batches

    if texts is None:
        texts = DEFAULT_TEXTS
    set_seed(seed)
    cfg = BaselineConfig(size=size, max_length=max_length)
    model, tokenizer, _ds, device, _amp = build_everything(cfg)
    model.train()

    shard_opt = ZeRO1ShardedOptimizer(model, lr=lr, world_size=world_size, rank=rank)
    optimizer_lr = lr  # no schedule in the equivalence config (matches baseline)

    logical_batches = fixed_batches(tokenizer=tokenizer, texts=texts,
                                    batch_size=batch_size * world_size, max_length=max_length)

    records: list[dict] = []
    for step in range(1, steps + 1):
        input_ids, labels = logical_batches[(step - 1) % len(logical_batches)]
        b = input_ids.shape[0] // world_size
        lo, hi = rank * b, (rank + 1) * b
        x, y = input_ids[lo:hi].contiguous(), labels[lo:hi].contiguous()
        global_tokens = int((labels[..., 1:] != -100).sum())

        # full local backward: every rank computes gradients over its shard
        # (all ranks NEED all gradients in flight — the sharding happens after)
        result = model(input_ids=x, labels=y)
        ce_sum = torch.nn.functional.cross_entropy(
            result.logits[..., :-1, :].reshape(-1, result.logits.size(-1)).float(),
            y[..., 1:].reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        loss = world_size * ce_sum / global_tokens
        loss.backward()

        # 1) reduce-scatter: gradients travel to their owners
        shard_opt.reduce_scatter_grads()
        # 2) global norm (collective!), clip, owner-only AdamW step
        gnorm = shard_opt.global_grad_norm()
        shard_opt.step_and_allgather(gnorm, grad_clip)
        shard_opt.zero_grad()

        loss_global = loss.detach().clone()
        if dist.is_initialized():
            dist.all_reduce(loss_global)
            loss_global /= world_size
        records.append(dict(step=step, loss=float(loss_global), grad_norm=float(gnorm)))
        if log and (step % 10 == 0 or step == steps):
            log(f"[zero1] step {step}/{steps} loss={records[-1]['loss']:.4f} gnorm={records[-1]['grad_norm']:.4f}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="in-house ZeRO-1 (sharded optimizer states)")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--size", default="tiny")
    parser.add_argument("--batch-size", type=int, default=2, help="per-rank batch size")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import os

    if not dist.is_initialized():
        dist.init_process_group("gloo", rank=int(os.environ["RANK"]),
                                world_size=int(os.environ["WORLD_SIZE"]), init_method="env://")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    out = run_metered(rank=rank, world_size=world_size, steps=args.steps, size=args.size,
                      batch_size=args.batch_size, max_length=args.max_length, seed=args.seed)
    if rank == 0:
        from parallel.data_parallel.common import meter_summary

        print(meter_summary(out["meter"], "zero1"), flush=True)
    dist.barrier()
    dist.destroy_process_group()


def run_metered(rank: int, world_size: int, **kw) -> dict:
    """Metered entry for the tests: ``{"records", "meter"}``."""
    from parallel.data_parallel.common import metered_entry

    return metered_entry(run_zero1, rank, world_size, **kw)


if __name__ == "__main__":
    main()
