# 01 — naive DP: a hand-written DDP core

The first data-parallelism chapter: the *same mechanism* `torch.nn.parallel.DistributedDataParallel`
implements, written out in ~200 readable lines (`naive_dp.py`) so every moving part is visible.
Read this before `02_ddp` — everything you write here exists in DDP as a C++ object.

## What data parallelism is

Every rank holds a **full model replica** and processes a **different shard of the batch**;
after backward, gradients are averaged so all replicas apply the identical update. Per step:

```
forward/backward on shard r  →  gradient g_r
allreduce SUM(g_0..g_{W-1}) / W  =  ∇ CE_mean(global batch)   ← same as single-process on the full batch
optimizer step (identical on every rank)
```

The equivalence contract (root `AGENTS.md`) rests on exactly this identity —
`tests/test_dp_equivalence.py` proves it step by step.

## The four mechanisms (all in `naive_dp.py`)

| # | Mechanism | Where | Why |
|---|---|---|---|
| 1 | **Identical start** — broadcast rank-0's parameters | `BucketAllReducer.broadcast_parameters` | replicas that start apart stay apart; the broadcast (not a shared seed) is the robust cluster contract |
| 2 | **Data sharding + global-batch loss** | `run_naive_dp` | the baseline's logical batch splits evenly; each rank optimizes `W·CE_sum(shard)/G` (G = global shifted-token count, known statically), so averaged gradients equal the baseline's |
| 3 | **Gradient bucketing** | `BucketAllReducer.__init__` | N gradients → few flat buffers; one collective per bucket. Few large messages ≫ many tiny ones |
| 4 | **Overlap** | `prepare` / `_launch` / `wait` | per-parameter autograd hooks fire in reverse order; a bucket's **async** allreduce launches as soon as its last gradient arrives, while backward keeps running; one `wait()` before the optimizer step |

Read `_Bucket.stage` and `_launch` together: hooks stage gradients *by slot* (hooks fire in
reverse order), the last-arriving gradient triggers `torch._foreach_copy_` into the flat buffer
and `dist.all_reduce(..., async_op=True)`; `wait()` drains, divides by W, and copies the averaged
values back into the `.grad` fields.

## Run

```bash
# L1 (CPU + gloo): 4 ranks, 30 steps
torchrun --nproc-per-node 4 parallel/data_parallel/01_naive/naive_dp.py --steps 30

# fewer/more ranks; per-rank batch size; bucket size
torchrun --nproc-per-node 2 parallel/data_parallel/01_naive/naive_dp.py --steps 3 --bucket-size-mb 0.5
```

Expected output (rank 0 only):

```
[16:43:46] [naive] step 2/2 loss=7.5531 gnorm=6.3658
{"all_reduce": {"count": 66, "bytes": 108178952}, "broadcast": {"count": 69, "bytes": 63919872}}
```

The JSON line is the CommsMeter dump: `all_reduce` = bucket allreduces + per-step loss scalar;
`broadcast` = the initial parameter broadcast (≈ model size, fp32).

## Numerical equivalence

```bash
.venv/bin/python -m pytest tests/test_dp_equivalence.py::test_dp_equivalence_fp32_strict -k naive
```

Passes with world_size 2 at fp32-strict tolerances (`atol=1e-6, rtol=1e-5`): the rank-sharded
data + global-batch token-mean loss + SUM→mean allreduce reproduce the baseline gradient *exactly*.

## Communication math (why the meter counts what it counts)

Per step, with Ψ parameters (fp32 → 4·Ψ bytes) and W ranks:

- **bucket allreduce**: each rank contributes Ψ·4 B of input (the meter's number). A ring
  allreduce actually moves `2·(W-1)/W · Ψ` per rank — the factor 2 is the chunked
  reduce + broadcast phases; see the ZeRO paper §"communication analysis";
- the **initial broadcast** (once per run, not per step) is ≈ Ψ·4 B;
- `--bucket-size-mb` trades message count vs pipelining: 13.5M params → ~3 buckets at 1 MB.

## What's deliberately NOT here

- no `ReduceOp.AVG` (gloo supports SUM + explicit divide; on NCCL, `AVG` moves the divide into
  the collective);
- no accumulation over micro-batches (gradient accumulation changes the normalization and
  belongs to the later chapters' discussions);
- no elastic membership, no fault tolerance — M6 topics.
