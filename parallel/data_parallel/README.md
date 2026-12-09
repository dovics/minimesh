# parallel/data_parallel — data parallelism (in progress)

This chapter will cover: naive DP (manual allreduce) → DDP → in-house ZeRO-1 → FSDP comparison, explaining bucketing and overlap.

Every implementation must pass the fixed-seed numerical-equivalence test: per-step loss / gradient norms compared against the `model/` single-process baseline, silent deviation never tolerated (see the root AGENTS.md).

This directory is a placeholder for now.
