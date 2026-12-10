# 03 — in-house ZeRO-1: sharding the optimizer states

DDP removes **no** memory: every rank holds params (Ψ) + grads (Ψ) + AdamW
states (2Ψ) — all in full. The ZeRO paper (Rajbhandari et al., 2020) removes
them one stage at a time by *partitioning optimizer states first*:

| Stage | Sharded term | DP memory (per rank) | Per-step comms (wire model) |
|---|---|---|---|
| DDP   | nothing      | Ψ + Ψ + 2Ψ           | allreduce 2·(W-1)/W·Ψ |
| **ZeRO-1** | Adam states | Ψ + Ψ + **2Ψ/W** | reduce-scatter grads (W-1)/W·Ψ + all-gather params (W-1)/W·Ψ |
| ZeRO-2 | + gradients | Ψ + **Ψ/W** + 2Ψ/W | same as ZeRO-1 |
| ZeRO-3 | + parameters | **Ψ/W + Ψ/W + 2Ψ/W** | + all-gather params *per layer* in fwd/bwd |

This chapter implements ZeRO-1 by hand in `train.py` (`ZeRO1ShardedOptimizer`):
full model + full gradients on every rank, but **each AdamW state lives only
on its parameter group's owner**.

## The three pieces

1. **Partition** (`partition_params`) — parameters split into `world_size`
   contiguous, byte-balanced groups of *complete* tensors; group `r` is owned
   by rank `r` (the only rank that allocates Adam state for it).
2. **Reduce-scatter gradients** (`reduce_scatter_grads`) — after backward,
   every rank has the full gradient; each group's flat gradient is reduced
   (SUM) **to its owner only** (`dist.reduce(dst=owner)`; production systems
   issue one `reduce_scatter_tensor` over a flat buffer — same wire volume,
   we keep the group loop because groups are parameter-aligned). The owner
   divides by W, reproducing the baseline gradient exactly.
3. **Owner-only update + all-gather** (`step_and_allgather`) — the owner clips
   with the *global* norm and runs AdamW on its group; every group is then
   broadcast so all ranks start the next step with identical weights.

### The subtle bit: the global grad norm

`clip_grad_norm_` needs ‖g‖ over **all** parameters, but after reduce-scatter
each rank holds only *its* group's gradients. Solution: every rank computes
Σ‖g_group‖² for its own (owned) group, one **scalar allreduce** closes the sum,
then each owner applies the identical `clip_coef`. Even the norm is a
collective in sharded-optimizer land — a detail real implementations get wrong.

torch's `clip_grad_norm_` computes per-tensor norms (`_foreach_norm`) and
reduces with `vector_norm`; our shard norm reproduces that grouping so the
reported number matches the baseline *bit for bit* — the equivalence test
caught a 1e-4 delta when we first summed per-element. (A real deviation —
the missing world_size divide in the reduce — showed up as exactly 2× gnorm.)

## Run

```bash
torchrun --nproc-per-node 4 parallel/data_parallel/03_zero1/train.py --steps 30
```

Expected output (excerpt, small preset 30M params, 2 ranks, 3 steps):

```
[comms] zero1 total=853.81 MB
[comms]   all_reduce                 x4           0.00 MB     ← norm + loss scalars
[comms]   broadcast                  x205       493.5 MB      ← all-gather of updated params
[comms]   reduce                     x4         360.3 MB      ← reduce-scatter of grads
```

Read the shape, not the totals: ZeRO-1 moves **the same bytes as DDP** (a
reduce-scatter + an all-gather pair to the allreduce's 2·(W-1)/W·Ψ) but the
*destination differs* — gradients land only at owners, and only the changed
parameters travel back. The win is memory: AdamW states shrink from 2Ψ to
2Ψ/W (30M-param model, 2 ranks: 240 MB → 120 MB of optimizer state).

## Numerical equivalence

The owner's update is the *same* `torch.optim.AdamW` on the same gradient as
the baseline, the clip uses the same global norm, and every rank re-broadcasts
its updated group — so the step-for-step contract holds exactly:

```bash
python -m pytest tests/test_dp_equivalence.py -k "zero1" -v
```

## ZeRO-2 / ZeRO-3 (documented, not implemented by hand)

- **ZeRO-2** also shards *gradients*: after the reduce-scatter, non-owners
  release their grads (Ψ + Ψ/W + 2Ψ/W memory); comms stay at the ZeRO-1 level
  (the all-gather becomes a broadcast of updated params only).
- **ZeRO-3** shards *parameters* too: all-gather them layer-by-layer for each
  forward, reshard right after; backward does the same with recompute.
  Writing this by hand is instructive once — and then you use the production
  implementation: chapter 04 (FSDP2).
