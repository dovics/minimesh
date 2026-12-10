"""naive_dp.py — a hand-written DDP core, in ~200 readable lines.

This is the "what DDP actually does" chapter: the same mechanism
``torch.nn.parallel.DistributedDataParallel`` implements, written out
explicitly so each moving part is visible:

1. **identical start** — every rank must begin from the *same* weights. We
   broadcast rank 0's parameters (DDP does exactly this at construction);
   a shared seed alone is not the robust contract on real clusters.
2. **data sharding** — the *logical* batch of the single-process baseline is
   split evenly across ranks (each rank sees ``batch_size/world_size``
   rows). The loss each rank optimizes is the **global-batch token mean**:
   ``L_r = W · CE_sum(shard_r) / G`` where ``G`` is the real-token count of
   the whole logical batch (known statically from the fixed batch — no
   communication). Averaging gradients over ranks then yields exactly
   ``∇ CE_mean(global batch)`` — the equivalence contract in
   ``tests/test_dp_equivalence.py`` is built on this identity.
3. **gradient bucketing** — N gradients are not N collectives: they are
   copied into a few flat buckets (``--bucket-size-mb``) and reduced one
   collective per bucket. Fewer, larger messages ≪ better bandwidth.
4. **overlap** — each parameter registers an autograd hook; hooks fire in
   reverse order as backward produces gradients, and a bucket launches its
   **async** allreduce as soon as its last gradient arrives, while backward
   keeps computing the next buckets. One ``wait()`` at the end of backward.

Usage (L1 tier, CPU + gloo)::

    torchrun --nproc-per-node 4 parallel/data_parallel/01_naive/train.py --steps 30
    torchrun --nproc-per-node 4 parallel/data_parallel/01_naive/train.py --steps 30 --check

``--check`` compares the per-step loss / grad-norm sequence against the
single-process baseline (the AGENTS.md equivalence contract).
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
    dp_logger,
)
from tests.utils import set_seed

REPO_ROOT  # noqa: F401  (import side effect: repo root already on sys.path)


# --------------------------------------------------------------- the core --


class _Bucket:
    """One flat buffer + the staging area for its parameters' gradients.

    ``slots[i]`` is the gradient of the i-th parameter of this bucket —
    hooks fire in *reverse* order, so staging by slot (not append order)
    keeps the copy-into-flat-buffer mapping correct.
    """

    __slots__ = ("params", "flat", "flat_views", "total", "pending", "slots", "launched")

    def __init__(self, params: list[torch.nn.Parameter], flat: torch.Tensor):
        self.params = params
        self.flat = flat
        # views into the flat buffer, one per parameter (the copy targets)
        self.flat_views = list(flat.split([p.numel() for p in params]))
        self.total = len(params)
        self.pending = self.total
        self.slots: list[torch.Tensor | None] = [None] * self.total
        self.launched = False

    def stage(self, index: int, grad: torch.Tensor) -> None:
        self.slots[index] = grad.reshape(-1)  # flat: _foreach_copy_ needs 1-D
        self.pending -= 1

    def reset(self) -> None:
        self.pending = self.total
        self.slots = [None] * self.total
        self.launched = False


class BucketAllReducer:
    """Hand-written DDP core: buckets + async allreduce over autograd hooks.

    Four mechanisms, each a method you can read on its own:

    - :meth:`broadcast_parameters` — identical start (mechanism 1);
    - :meth:`prepare` — per-parameter autograd hooks (mechanism 3);
    - :meth:`_launch` — bucketing + async allreduce (mechanisms 2+3);
    - :meth:`wait` — drain the async allreduces, SUM → mean, write back.
    """

    def __init__(self, model: torch.nn.Module, bucket_size_mb: float = 1.0):
        self.model = model
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1

        # ---- bucket layout: greedy fill of flat fp32 buffers -------------
        limit = bucket_size_mb * 1024 * 1024
        groups: list[list[torch.nn.Parameter]] = [[]]
        cur = 0
        for p in self.params:
            nbytes = p.numel() * p.element_size()
            if cur + nbytes > limit and groups[-1]:
                groups.append([])
                cur = 0
            groups[-1].append(p)
            cur += nbytes
        self.buckets = [_Bucket(ps, torch.zeros(sum(p.numel() for p in ps))) for ps in groups]
        self.param_bucket: dict[int, tuple[_Bucket, int]] = {}
        for b in self.buckets:
            for i, p in enumerate(b.params):
                self.param_bucket[id(p)] = (b, i)
        self._works: list = []
        self._hook_handles: list = []
        self.allreduce_count = 0      # mechanism visualization: #collectives
        self.wire_bytes = 0           # raw wire volume this rank put on the wire

    # -- mechanism 1: identical start ----------------------------------------
    def broadcast_parameters(self) -> None:
        """Rank 0's parameters → every rank (byte volume ≈ model size)."""
        for tensor in self.model.state_dict().values():
            dist.broadcast(tensor, src=0)

    # -- mechanism 3: overlap via autograd hooks ------------------------------
    def prepare(self) -> None:
        """Install one hook per leaf parameter. Hooks fire in reverse order;
        the last-arriving gradient of a bucket triggers its async allreduce
        while backward keeps running — that is the overlap."""
        for p in self.params:
            p.register_hook(self._make_hook(p))

    def _make_hook(self, p: torch.nn.Parameter):
        bucket, slot = self.param_bucket[id(p)]

        def hook(grad):
            bucket.stage(slot, grad)
            if bucket.pending == 0 and not bucket.launched:
                bucket.launched = True
                self._launch(bucket)
            return None

        return hook

    def _launch(self, bucket: _Bucket) -> None:
        torch._foreach_copy_(bucket.flat_views, bucket.slots)
        work = dist.all_reduce(bucket.flat, op=dist.ReduceOp.SUM, async_op=True) if dist.is_initialized() else None
        self._works.append(work)
        self.allreduce_count += 1
        self.wire_bytes += bucket.flat.numel() * bucket.flat.element_size()

    # -- drain -----------------------------------------------------------------
    def wait(self) -> None:
        """Block until every bucket's allreduce is done; SUM → mean; copy back."""
        for work in self._works:
            if work is not None:
                work.wait()
        factor = 1.0 / self.world_size
        for b in self.buckets:
            b.flat.mul_(factor)
            torch._foreach_copy_([p.grad.view(-1) for p in b.params], b.flat_views)
        self._works.clear()

    def reset_step(self) -> None:
        for b in self.buckets:
            b.reset()
        self._works.clear()


# --------------------------------------------------------------- the loop --


def run_naive_dp(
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
    bucket_size_mb: float = 1.0,
    log=None,
) -> list[dict]:
    """Naive-DP training loop. Returns per-step records (identical on all
    ranks: the loss each rank records is the *global* loss, see below)."""
    from model.baseline import BaselineConfig, build_everything
    from tests.equivalence import DEFAULT_TEXTS, fixed_batches

    if texts is None:
        texts = DEFAULT_TEXTS
    set_seed(seed)  # same init everywhere (belt) + broadcast (suspenders)
    cfg = BaselineConfig(size=size, max_length=max_length)
    model, tokenizer, _ds, device, _amp = build_everything(cfg)
    model.train()

    reducer = BucketAllReducer(model, bucket_size_mb=bucket_size_mb)
    if dist.is_initialized():
        reducer.broadcast_parameters()
    reducer.prepare()  # per-parameter autograd hooks → bucketed async allreduce

    optimizer = optim.AdamW(model.parameters(), lr=lr)
    # The logical batch = what the baseline sees with batch_size = per-rank × W.
    # Every rank slices out its own shard; the token count is computed on the
    # full logical batch (pure function of the fixed batch — no communication).
    logical_batches = fixed_batches(tokenizer=tokenizer, texts=texts,
                                    batch_size=batch_size * world_size, max_length=max_length)

    records: list[dict] = []
    for step in range(1, steps + 1):
        input_ids, labels = logical_batches[(step - 1) % len(logical_batches)]
        b = input_ids.shape[0] // world_size
        lo, hi = rank * b, (rank + 1) * b
        x, y = input_ids[lo:hi].contiguous(), labels[lo:hi].contiguous()
        # global real-token count of the whole logical batch over the *shifted*
        # targets (labels[..., 1:], the model's own CE normalization; pure
        # function of the fixed batch — no communication needed).
        global_tokens = int((labels[..., 1:] != -100).sum())

        optimizer.zero_grad(set_to_none=False)
        result = model(input_ids=x, labels=y)
        ce_sum = torch.nn.functional.cross_entropy(
            result.logits[..., :-1, :].reshape(-1, result.logits.size(-1)).float(),
            y[..., 1:].reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        # global-batch normalization: d(W·sum_r/G)/dθ averaged over W ranks
        # == d(CE_mean(global batch))/dθ  (the equivalence contract).
        loss = world_size * ce_sum / global_tokens
        loss.backward()          # hooks fire → bucketed async allreduce
        reducer.wait()           # drain; SUM → mean; averaged grads in .grad

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        reducer.reset_step()

        # the reported loss: the rank-average of W·CE_sum(shard)/G is exactly
        # the baseline's CE mean over the logical batch — one extra allreduce
        # of a scalar per step keeps every rank's records identical.
        loss_global = loss.detach().clone()
        if dist.is_initialized():
            dist.all_reduce(loss_global)
            loss_global /= world_size
        records.append(dict(step=step, loss=float(loss_global), grad_norm=float(grad_norm)))
        if log and (step % 10 == 0 or step == steps):
            log(f"[naive] step {step}/{steps} loss={records[-1]['loss']:.4f} gnorm={records[-1]['grad_norm']:.4f}")
    return records


def spawn_main(rank: int, world_size: int, port: int, **kw) -> list[dict] | None:
    """Standalone entry (no torchrun): init gloo on a fixed tcp port, run,
    print the comms summary. Spawn/subprocess runners may call this directly;
    the equivalence tests call ``run_naive_dp`` through ``common.spawn_dp``."""
    import os

    if "RANK" in os.environ:
        rank, world_size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if not dist.is_initialized():
        dist.init_process_group("gloo", rank=rank, world_size=world_size,
                                init_method=f"tcp://127.0.0.1:{port}")
    from parallel.data_parallel.common import metered_entry

    out = metered_entry(run_naive_dp, rank, world_size, **kw)
    if rank == 0:
        import json

        print(json.dumps(out["meter"]["ops"]), flush=True)
    return out["records"]


def run_metered(rank: int, world_size: int, **kw) -> dict:
    """Metered entry for the tests: ``{"records", "meter"}``."""
    from parallel.data_parallel.common import metered_entry

    return metered_entry(run_naive_dp, rank, world_size, **kw)


def main() -> None:
    parser = argparse.ArgumentParser(description="naive DP (hand-written buckets + async allreduce)")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--size", default="tiny")
    parser.add_argument("--batch-size", type=int, default=2, help="per-rank batch size")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--bucket-size-mb", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    spawn_main(rank=0, world_size=1, port=29500, steps=args.steps, size=args.size,
               batch_size=args.batch_size, max_length=args.max_length,
               bucket_size_mb=args.bucket_size_mb, seed=args.seed)


if __name__ == "__main__":
    main()
