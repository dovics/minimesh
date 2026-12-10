# 04 — FSDP2: the production ZeRO-3 (`fully_shard`)

PyTorch 2.x's FSDP2 — `torch.distributed.fsdp.fully_shard`, the DTensor-based
rewrite of FSDP1 — is what chapter 03 hand-wrote, taken to ZeRO-3:
**parameters, gradients, and optimizer states are all sharded**; parameters
are all-gathered just-in-time per module and resharded immediately after use.

## What this chapter shows

```python
for block in model.model.layers:
    fully_shard(block, reshard_after_forward=True)   # per-block comm granularity
fully_shard(model, reshard_after_forward=False)      # root: embed/norm/lm_head
```

- **Per-block wrapping is the design point.** The all-gather happens one
  transformer block at a time and overlaps with compute — that is the
  production answer to "naive ZeRO-3 gathers the whole model each step".
- **Tied embeddings**: MiniMind ties `lm_head` to `embed_tokens`. Sharing a
  parameter across two FSDP groups breaks the backward (fp32-meta error); the
  recipe here keeps the tie inside one group (the root), which is also what
  you'd do in production.
- **`reshard_after_forward`** toggles the memory/communication trade:
  `True` = reshard after every block's forward (ZeRO-3 semantics, lowest
  memory, all-gather again in backward); `False` = keep unsharded (DDP-like
  peak memory, less communication). Try `--no-reshard` and compare meters.

## Run

```bash
torchrun --nproc-per-node 4 parallel/data_parallel/04_fsdp/train.py --steps 30
# resharding off (more memory, less comm):
torchrun --nproc-per-node 4 parallel/data_parallel/04_fsdp/train.py --steps 30 --no-reshard
```

Expected meter (small preset, 2 ranks, 3 steps — the *inverse* of the DDP
meter: everything is visible):

```
[comms] fsdp2 total=700.94 MB
[comms]   all_gather_single          x26        340.6 MB      ← unshard params (fwd+bwd)
[comms]   reduce_scatter_single      x14        360.3 MB      ← shard grads (bwd)
```

FSDP2 *does* route through the Python-visible `torch.distributed` functions
(`all_gather_single` / `reduce_scatter_single` on torch 2.15), so the meter
sees the full ZeRO-3 pattern: all-gather per block-group on the way down,
reduce-scatter on the way back. Compare with the ZeRO-1 chapter: same two
primitive *families*, but parameter all-gathers now happen per block, inside
the forward — the overlap FSDP buys.

## Numerical equivalence — and the one honest caveat

Same loop, same loss contract. The per-step **loss** matches the baseline at
fp32-strict tolerances (max |Δ| ≈ 3e-6 on 2 ranks). The **grad-norm** carries
a ~2e-4 *relative* reduction-order delta: FSDP2's reduce-scatter pre-divides
/post-divides fragments internally and computes the norm over DTensor
shards — a different summation order than `clip_grad_norm_` on full grads.
That is a rounding-order difference, not an algorithmic deviation (a real
bug — e.g. the missed divide in chapter 03 — shows up at 2× the value, as the
ZeRO chapter's equivalence test demonstrated).

The test therefore uses a labeled two-tier tolerance:

```bash
python -m pytest tests/test_dp_equivalence.py -k "fsdp" -v
```

| metric | tolerance | rationale |
|---|---|---|
| loss | fp32-strict (1e-6 + 1e-5·\|loss\|) | the forward is untouched by FSDP2's reduction order |
| grad-norm | rel ≤ 1e-3, labeled | reduction-order delta from sharded norms + pre/post-divide |

This is exactly the AGENTS.md policy: bf16/exotic paths may relax tolerances
**but must be labeled and justified** — silent deviation is never tolerated.

## Why gloo works here

`fully_shard` is backend-agnostic on torch 2.15 (all-gathers /
reduce-scatters issue through `dist.all_gather_single` /
`reduce_scatter_single`); only the symmetric-memory fast paths demand NCCL.
That's why this chapter is L1-runnable — and why the CommsMeter can count
FSDP2's traffic with the same Python-level hooks as the hand-written chapters.
