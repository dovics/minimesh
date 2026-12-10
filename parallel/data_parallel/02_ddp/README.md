# 02 — DDP: the production data-parallel wrapper

Same model, same data contract, same loss normalization as `01_naive` — but the
gradient synchronization is `torch.nn.parallel.DistributedDataParallel`'s C++
Reducer. This chapter exists so you can map every hand-written piece from
`01_naive` onto its production counterpart:

| `01_naive` (hand-written) | DDP (C++ Reducer) |
|---|---|
| `broadcast_parameters` at setup | broadcast at construction (`_sync_module_states`) |
| `_Bucket` flat buffers | reducer buckets (`bucket_cap_mb`) |
| `_foreach_copy_` staging | `gradient_as_bucket_view=True` — grads *are* bucket views |
| `register_hook` per param | pre-built autograd graph traversal + hooks |
| async allreduce per bucket | async allreduce per bucket (launch order = reverse) |
| `wait()` before step | join inside `backward()` return |
| manual divide by W | divide folded into the allreduce (`AVG` on NCCL) |

## The DDP-specific knobs this chapter demonstrates

```python
ddp = DistributedDataParallel(
    model,
    bucket_cap_mb=1.0,           # bucket size — see 01 for why buckets exist
    gradient_as_bucket_view=True,  # zero-copy staging (01's copy, in C++)
    static_graph=True,           # graph never changes → skip re-discovery
)
```

- **Static graph & bucket rebuild**: after step 1 DDP reorders buckets by the
  *actual* gradient-ready order; `static_graph=True` trusts that order onward.
- **`find_unused_parameters`**: DDP expects a gradient for *every* parameter —
  a frozen head or conditional branch would hang the allreduce without it.
  The tutorial models are fully used, so the flag stays off (and the README
  notes what would happen otherwise).
- **What DDP does NOT overlap**: the *reported* loss allreduce (our per-step
  scalar) is ours, outside backward — a good reminder that logging
  synchronizations are separate from gradient synchronization.

## Run

```bash
torchrun --nproc-per-node 4 parallel/data_parallel/02_ddp/train.py --steps 30
```

Expected output (excerpt, tiny preset, 2 ranks, 3 steps):

```
[16:42:22] [ddp] step 3/3 loss=6.5087 gnorm=5.1732
[comms] ddp total=0.00 MB
[comms]   all_reduce                 x3           0.00 MB
```

**Why does the meter show ~0 bytes?** This is the teaching point: DDP's
gradient allreduces are issued by the *C++ Reducer*, which calls the
collective implementation directly — they never pass through the Python
`torch.distributed` module functions the CommsMeter wraps. Only our explicit
loss-scalar allreduce is visible. The naive chapter (01) proves the wire
volume is the same (≈ Ψ·4 B per step in buckets); DDP just does it below
Python's line of sight. (A C++-level hook — e.g. a ProcessGroupNCCL wrapper —
is L2-tier material and listed in the L2 checklist.)

## Numerical equivalence

Same contract, same result: 2 ranks match the single-process baseline
step-for-step at fp32-strict tolerances:

```bash
python -m pytest tests/test_dp_equivalence.py -k "ddp" -v
```

## Differences vs 01 worth noticing when you read the code

1. `zero_grad(set_to_none=False)` — DDP's bucket views live in `.grad`;
   setting grads to `None` would break `gradient_as_bucket_view`'s invariants.
2. No `wait()` call: `backward()` *returns after* allreduces complete (the
   Reducer joins at the end), so the "drain" step of 01 disappears into the API.
3. `static_graph=True` also enables the 1-step-delayed bucket rebuild —
   a real overlap optimization this chapter inherits for free.
