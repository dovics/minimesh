# parallel/ — distributed-parallelism chapters (filled in as the tutorial progresses)

Each subdirectory is one self-contained, independently runnable and verifiable chapter:

| Subdirectory | Content | Status |
|---|---|---|
| `data_parallel/` | Data parallelism: naive DP → DDP → in-house ZeRO-1 → FSDP comparison | in progress |
| `tensor_parallel/` | Tensor parallelism: Megatron-style column/row parallel, head-split attention | in progress |
| `pipeline_parallel/` | Pipeline parallelism: GPipe → hand-written 1F1B, bubble visualization | in progress |

The 3D combination (DP×TP×PP) ships as its own chapter once all three are done.

Shared rule (see the root AGENTS.md): every parallel implementation must pass the fixed-seed numerical-equivalence test — per-step loss / gradient norms compared against the `model/` single-process baseline, silent deviation never tolerated.

## How parallel/ integrates with model/

`model/` is the vendored upstream MiniMind model code (single-process, zero distributed dependencies); chapters in this directory import it and add only distributed logic (sharding, communication, scheduling). Full contract in `model/README.md` under "How parallel/ integrates with model/":

- TP parallel layers directly replace upstream modules' standard-named linear layers (`q_proj/k_proj/v_proj/o_proj`, `gate_proj/up_proj/down_proj`); PP slices `model.model.layers` across ranks — upstream model code stays untouched;
- Each chapter's training script shares the same model, the same data (the official MiniMind dataset), and the same seed with the single-process baseline; `tests/` asserts numerical equivalence.
