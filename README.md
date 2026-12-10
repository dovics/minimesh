# minimesh — Mini LLM Distributed Training Tutorial

A hands-on distributed-training tutorial built on a **10M–50M parameter mini GPT (the official MiniMind model)**: data parallelism (naive DP → DDP → ZeRO-1 → FSDP), tensor parallelism (Megatron-style TP), pipeline parallelism (GPipe → 1F1B), and their **3D combination** — all running in Kubernetes containers, on a single multi-GPU machine or across multiple machines over RDMA.

> The model reuses the upstream [minimind](https://github.com/jingyaogong/minimind) implementation (Apache-2.0, vendored into `model/`); training data and tokenizer come from its official releases, so results are directly comparable with upstream. **The tutorial's own contribution is distributed parallelism**: the `parallel/` chapters (DP/DDP/ZeRO/FSDP, Megatron TP, GPipe/1F1B, 3D combination) and the `deploy/` orchestration, implemented from papers and official PyTorch docs. Focus: **correctness + mechanism visualization** (communication volume, pipeline bubble, memory footprint) — not absolute performance on small models.

## Three-tier verification strategy (the tutorial's core method)

Distributed environments are hard to set up, so this tutorial decouples "parallel logic" from "communication backend / hardware", verifying the same training code across three tiers:

```
L1  CPU + gloo        multi-process on one machine / in containers  → parallel-logic correctness, numerical equivalence (runs anywhere)
L2  single node, multi-GPU + NCCL    real GPUs                       → real communication, memory savings (checklist provided when no GPU)
L3  multi-node K8s + RDMA    GPU Operator + Multus + SR-IOV         → cross-node scaling, deployment docs + checklist
```

- **L1** is the tutorial's default tier: `torch.distributed` with the gloo backend simulates multiple ranks on CPU; all DP/TP/PP mechanics (allreduce, communication pairs, 1F1B scheduling) are verifiable for correctness.
- **L2** uses NCCL to verify real GPU communication and memory savings; without GPUs we ship the image plus a verification checklist marked as unverified.
- **L3** depends on a real cluster; we deliver deployment docs (RDMA networking, nccl-tests checklist). Training code never changes across tiers.

## Layout

```
model/      The official MiniMind model (vendored upstream code + official tokenizer) + data pipeline + baseline.py (13M/26M/64M presets)
parallel/   Distributed-parallelism chapters: data_parallel (DP/DDP/ZeRO/FSDP), tensor_parallel (Megatron TP), pipeline_parallel (GPipe/1F1B) (in progress)
deploy/     Container images (CPU/CUDA) + kind cluster + torchrun multi-pod manifests
docs/       Environment setup, RDMA multi-node deployment, etc.
tests/      Numerical-equivalence tooling: every parallel implementation must match the single-process baseline
```

Directories marked "in progress" have READMEs describing the plan and will be filled in as the tutorial progresses.

### Data parallelism (chapter M2, complete)

```bash
# the four DP modes, one command each (L1: CPU + gloo, no GPU required)
torchrun --nproc-per-node 4 parallel/data_parallel/01_naive/naive_dp.py --steps 30
torchrun --nproc-per-node 4 parallel/data_parallel/02_ddp/train.py    --steps 30
torchrun --nproc-per-node 4 parallel/data_parallel/03_zero1/train.py  --steps 30
torchrun --nproc-per-node 4 parallel/data_parallel/04_fsdp/train.py   --steps 30

# fixed-seed numerical equivalence vs the single-process baseline (the hard rule)
python -m pytest tests/test_dp_equivalence.py -v
```

See [`parallel/data_parallel/README.md`](parallel/data_parallel/README.md) for the per-chapter mechanism notes and the comms/memory comparison tables.

## Quick start

### 0. Prerequisites

Linux/macOS + Python 3.10+. The development machine used for verification: Arch Linux, 24 cores, docker/kind available. Full setup in [`docs/environment.md`](docs/environment.md).

```bash
# CPU-only torch (for local verification; the tutorial itself runs in the deploy/images/ container images)
uv venv && uv pip install -r requirements.txt
# or
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

### 1. Local torchrun hello-world (L1, ≥4 processes)

```bash
torchrun --nproc-per-node=4 deploy/torchrun/hello_distributed.py --backend gloo
```

Expected output (excerpt): each rank prints its rank/local_rank/world_size, and all allreduce sums agree at `sum_rank = 0+1+2+3 = 6`.

### 2. Multi-pod torchrun inside a kind cluster (CPU/gloo)

```bash
kind create cluster --config deploy/kind/kind-config.yaml    # cluster name: minimesh-dev
kind load docker-image minimesh:cpu --name minimesh-dev
kubectl create namespace minimesh
kubectl apply -f deploy/torchrun/
kubectl -n minimesh logs hello-plain-0 -c pytorch    # each pod prints rank + allreduce result
```

How the multi-pod networking works (StatefulSet stable DNS + c10d rendezvous, no operator) and the full steps: [`deploy/README.md`](deploy/README.md) and [`docs/environment.md`](docs/environment.md).

### 3. (With GPUs) Single-node multi-GPU NCCL

```bash
torchrun --nproc-per-node=<#GPUs> deploy/torchrun/hello_distributed.py --backend nccl
```

Without GPUs this tier ships only the image and a verification checklist (see `docs/`), marked as pending GPU verification.

## Roadmap

From simple to advanced; each topic is a self-contained, runnable chapter:

1. **Getting started: environment & first distributed program** (done): two images, local kind cluster, torchrun hello-world
2. **Single-process baseline: train the official MiniMind model** (done): vendored model + data pipeline (`model/dataset.py`) + baseline (`model/baseline.py`) + equivalence harness & golden archive (`tests/`)

   ```bash
   # download the official pretraining data once (~1.2GB, gitignored; mirror supported)
   curl -L -C - -o data/pretrain_t2t_mini.jsonl \
     https://hf-mirror.com/datasets/jingyaogong/minimind_dataset/resolve/main/pretrain_t2t_mini.jsonl

   # 50 optimizer steps, tiny preset; loss curve → out/baseline/loss_curve.*.json/csv
   python model/baseline.py --steps 50 --size tiny

   # determinism self-check: same seed twice → step-identical curves (exits 1 on drift)
   python model/baseline.py --steps 50 --size tiny --determinism-selfcheck

   # equivalence harness + golden archive (what every parallel chapter is tested against)
   python -m pytest tests/
   ```

   Expected output (excerpt): `[baseline] step 5/5 loss=8.3448 gnorm=1.5431 …` — loss starts at ≈ ln(6400) ≈ 8.76 and falls from the first steps. Details, presets (13M/26M/64M) and upstream-log comparison: [`model/README.md`](model/README.md) and [`tests/README.md`](tests/README.md).
3. **Data parallelism**: naive DP → DDP → ZeRO-1 → FSDP
4. **Tensor parallelism**: Megatron-style TP
5. **Pipeline parallelism**: GPipe → 1F1B
6. **3D combination & multi-node K8s**: DeviceMesh + multi-pod torchrun + RDMA deployment docs
7. **Elasticity & observability**: torchrun elastic, fault recovery, DCGM/Prometheus dashboards, performance comparison report

## Conventions

See [AGENTS.md](AGENTS.md) (code style, three-tier verification, the fixed-seed numerical-equivalence hard rule).

## License

This repository's own code is MIT. The vendored upstream model code in `model/` follows [Apache-2.0](model/LICENSE.minimind) (jingyaogong/minimind); the training data follows its release terms (Apache-2.0 / CC-BY-NC-2.0).
