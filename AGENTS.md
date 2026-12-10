# AGENTS.md — Contribution & Development Conventions

This repository implements the minimesh tutorial: a distributed-training tutorial for a mini LLM (10M–50M parameters) covering DP/DDP/ZeRO/FSDP, Megatron-style TP, GPipe/1F1B PP, and their 3D combination, running in Kubernetes containers.

> **The model reuses upstream MiniMind directly**: the `model/` directory of upstream [`jingyaogong/minimind`](https://github.com/jingyaogong/minimind) (Apache-2.0) is vendored as a snapshot into `model/` (see the root [`VENDORED.md`](VENDORED.md) for the pinned commit and sync method); training data and tokenizer likewise come from its official releases ([`jingyaogong/minimind_dataset`](https://huggingface.co/datasets/jingyaogong/minimind_dataset)), keeping everything upstream-compatible and directly comparable.
> **What this tutorial writes itself**: the distributed-parallelism implementations (`parallel/`), the single-process baseline (`model/baseline.py`, to come), and the deployment orchestration (`deploy/`). Only papers (Megatron-LM, GPipe, PipeDream-Flush, ZeRO, FSDP, etc.) and official PyTorch docs are referenced for those parts.

## Layout

```
model/      The official MiniMind model (vendored upstream model/ code + official tokenizer)
parallel/   Distributed-parallelism chapters: data_parallel / tensor_parallel / pipeline_parallel (in progress)
deploy/     Images & cluster orchestration: images/ (Dockerfiles) + kind/ (local cluster) + torchrun/ (multi-pod manifests)
docs/       Environment setup, RDMA multi-node deployment, etc.
tests/      Numerical-equivalence harness and unit tests
```

Every parallelism chapter is runnable on its own, with a README covering theory + how to run + expected output.

## Three-tier verification strategy

All parallel implementations follow the same three tiers; training code never changes per environment:

| Tier | Environment | What is verified |
|----|------|----------|
| L1 | CPU + gloo (multi-process / containers) | parallel-logic correctness, numerical equivalence |
| L2 | single node, multi-GPU + NCCL | real communication, memory savings |
| L3 | multi-node K8s + RDMA (RoCE/IB) | cross-node scaling, deployment |

Without GPUs, L2 ships "image + verification checklist" marked as pending verification; it never blocks the main line.

## Hard rule: fixed-seed numerical equivalence

**This is the single most important rule in this repository.**

- Every parallel implementation (DP/TP/PP/3D, ZeRO, FSDP wrappers) must pass a numerical-equivalence comparison against the **single-process baseline**:
  - with a fixed seed, the per-step loss sequence, gradient norms, and parameter snapshots must match the baseline;
  - fp32 tolerances are strict (default `atol=1e-6, rtol=1e-5`); bf16 experiments may relax them but must be labeled;
  - **silent deviation is never tolerated**: a failing equivalence test blocks merge.
- Equivalence tooling lives in `tests/` (`equivalence.py`: `run_baseline` / `compare_runs`, golden archive in `tests/golden/`) and is reused by later chapters — a chapter's test regenerates the baseline in-process with the same seed and calls `compare_runs`; `tests/golden/baseline.json` is the committed tripwire.
- Commit messages and PR descriptions must name the equivalence tests that passed (e.g. `tests/test_dp_equivalence.py::test_loss_matches_baseline`).

## model/ ↔ parallel/ integration contract

- `model/` is the only model implementation (vendored upstream, single-process, zero distributed dependencies); each `parallel/*` chapter imports it and adds only distributed logic (sharding, communication, scheduling) — **never copy or modify** the upstream model code;
- TP/PP replace upstream modules' standard-named linear layers (`q_proj/k_proj/v_proj/o_proj`, `gate_proj/up_proj/down_proj`) by direct instance substitution, and slice `model.model.layers` for PP (verified to work); the model trunk never changes for parallelism;
- Full contract in `model/README.md` under "How parallel/ integrates with model/".

## Code style

- Python 3.10+; type hints where practical; tutorial code favors **readability**, key mechanisms must have comments explaining the "why".
- All randomness goes through `tests/utils.py::set_seed`; bare `torch.manual_seed` scattered in business code is not allowed.
- Data order is never hand-rolled: `model/dataset.py::shard_permutation(seed, epoch, rank, world_size)` is the single source (per-epoch randperm, rank-sharded), reused by every parallel chapter.
- Communication code chooses its backend (gloo/nccl) explicitly and states which verification tier uses it.
- No heavyweight dependencies; the core is only `torch` + `transformers` (upstream model dependency), recorded in the root `requirements.txt`.
- Every chapter README must include: brief theory, run commands, expected output samples.

## Kubernetes / cluster

- kind cluster names carry the `minimesh-` prefix (e.g. `minimesh-dev`) to avoid clashing with other clusters on the dev machine.
- Orchestration manifests and image builds live in `deploy/` (images/kind/torchrun subdirs); environment-specific details are never hardcoded into training code.
- Performance observation favors enlarged shapes (long sequences / wide vocab / repeated layers) over small-model absolute performance.
