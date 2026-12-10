# parallel/data_parallel — chapter M2: data parallelism

Four modes, one model (vendored MiniMind), one data contract, one
equivalence rule: **with a fixed seed, every mode must match the
single-process baseline step-for-step** (loss, grad-norm — see
`tests/test_dp_equivalence.py`). Silent deviation is never tolerated
(root [`AGENTS.md`](../../AGENTS.md)).

## The four chapters

| Chapter | What it teaches | Sharding | Comms per step (wire model, Ψ = param bytes) |
|---|---|---|---|
| [`01_naive/`](01_naive/) | hand-written DDP core: broadcast, bucketing, autograd-hook overlap | nothing | allreduce ≈ Ψ (buckets) + scalars |
| [`02_ddp/`](02_ddp/) | the real `DistributedDataParallel` and its knobs | nothing | same as 01 — but below Python's visibility |
| [`03_zero1/`](03_zero1/) | in-house ZeRO-1: sharded AdamW, reduce-scatter + all-gather | optimizer states | reduce Ψ + broadcast ≈ Ψ |
| [`04_fsdp/`](04_fsdp/) | FSDP2 (`fully_shard`) — production ZeRO-3 | params+grads+Adam | all-gather + reduce-scatter, per block |

Read in order. The mechanism chain: 01 builds the machinery by hand → 02
shows the production version of the same machinery → 03 removes a memory
term (optimizer states) → 04 removes all of them (ZeRO-3) with production
quality.

## Run any chapter

```bash
# the tutorial entry: torchrun (L1 = CPU + gloo, no GPU required)
torchrun --nproc-per-node 4 parallel/data_parallel/01_naive/naive_dp.py --steps 30
torchrun --nproc-per-node 4 parallel/data_parallel/02_ddp/train.py    --steps 30
torchrun --nproc-per-node 4 parallel/data_parallel/03_zero1/train.py  --steps 30
torchrun --nproc-per-node 4 parallel/data_parallel/04_fsdp/train.py   --steps 30
```

Each chapter directory has its own README (mechanism, expected output,
what to notice). Tests:

```bash
python -m pytest tests/test_dp_equivalence.py -v   # the hard rule, all four modes
python -m pytest tests/test_dp_metrics.py -v       # comms-meter structure per mode
```

## The shared plumbing (`common.py`)

- `dp_init` / `dp_logger` — process group from torchrun's env; backend is
  nccl when a CUDA device is visible, gloo otherwise (same command on L1/L2);
- `CommsMeter` — the wire-byte counter: wraps the module-level collectives in
  `torch.distributed` (including the `*_single` functions FSDP2 calls);
  counts the message volume each rank puts on the wire per call;
- `metered_entry` / `meter_summary` — the `{records, meter}` envelope the
  chapter mains and the tests share;
- `spawn_dp` — one subprocess per rank over gloo/tcp (the torchrun mental
  model inside pytest; torchrun remains the primary launch path);
- `load_chapter` — imports chapters whose directories start with digits
  (`01_naive/` is not a legal package name).

## Mechanism visualization

`collect_metrics.py` produces `out/m2/comms_comparison.json` — per-mode
wire traffic under identical (seed, model, batch, steps):

```bash
python parallel/data_parallel/collect_metrics.py --steps 3 --size small
```

Measured on this repo's reference box (small preset ≈ 30M params, fp32,
2 ranks, 3 steps, max_length 128; **ratios** are the point, not absolutes):

| mode | ops the meter sees | wire volume (3 steps) | reading |
|---|---|---|---|
| naive DP | all_reduce ×66, broadcast ×69 (once) | 493.5 MB | buckets + the init broadcast |
| DDP | all_reduce ×3 | ~0 MB | the C++ Reducer bypasses Python hooks — see 02 README |
| ZeRO-1 | reduce ×4, broadcast ×205 | 853.8 MB | grads to owners + param all-gather |
| FSDP2 | all_gather_single ×26, reduce_scatter_single ×14 | 700.9 MB | ZeRO-3, per-block granularity |

Memory (the other half of the story, from the mechanisms):

| mode | params | grads | AdamW states |
|---|---|---|---|
| naive DP / DDP | Ψ | Ψ | 2Ψ |
| ZeRO-1 | Ψ | Ψ | **2Ψ/W** |
| FSDP2 | **Ψ/W** | **Ψ/W** | **2Ψ/W** |

On CPU the absolute numbers come from process RSS (no CUDA allocator on L1);
the L2 tier re-collects with `torch.cuda.max_memory_allocated` — the
`collect_metrics.py` command is unchanged.

## Data contract (shared by all four)

The logical batch of the baseline at `batch_size = per_rank × world_size`
is split evenly across ranks; each rank's loss is
`W · CE_sum(shard) / G` (G = global shifted-token count), so the rank-averaged
gradient equals `∇CE_mean(global batch)` — the identity the equivalence tests
are built on. Data order comes from `model/dataset.py::shard_permutation`
(the single source of data order, per AGENTS.md).
