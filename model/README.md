# model/ — the official MiniMind model (vendored upstream code)

**The model directly reuses the upstream MiniMind implementation** (`jingyaogong/minimind`, Apache-2.0) instead of rewriting one. Why:

- Using **the same model code + the same official dataset + the same tokenizer as MiniMind** means training results line up with upstream directly, with no need to validate a from-scratch model implementation;
- The tutorial's focus is **distributed parallelism** — the model is just the training subject, so the model part is delegated upstream and all development effort goes to the `parallel/` chapters and `deploy/` orchestration;
- The upstream model code is a standalone `nn.Module` (zero distributed dependencies) that can be wrapped in DDP or have layers swapped for parallel ones — see the integration contract below.

## How upstream code enters this repository

The upstream `model/` directory is embedded as a **vendored snapshot** (`model_minimind.py` + `tokenizer.json` + `tokenizer_config.json`, ~500KB). The pinned upstream commit and byte-for-byte hashes are recorded in the root [`VENDORED.md`](../VENDORED.md), along with sync methods. Benefits:

- clone this repo and everything works, no upstream reachability required (friendly to K8s container builds / offline environments);
- when upstream updates, re-snapshot per VENDORED.md (or upgrade to git subtree); local additions (this README, the LICENSE copy) are untouched;
- license and attribution live next to the files and in the root docs, per Apache-2.0.

## Contents

- `model_minimind.py`: the vendored upstream model (MiniMindConfig + MiniMindForCausalLM, RoPE + RMSNorm + SwiGLU + GQA, Qwen3-style layer naming)
- `tokenizer.json` / `tokenizer_config.json`: the official MiniMind tokenizer (6400 vocab)
- `dataset.py` (written here): the pretraining data pipeline — `{"text": ...}` JSONL → `[bos] + tokens + [eos]` → pad → next-token labels — semantics aligned with the upstream `dataset/lm_dataset.py::PretrainDataset` but reimplemented (~90 lines, no `datasets` dependency), with seed-derived deterministic shuffling/sharding that every parallel chapter reuses
- `baseline.py` (written here): the single-process training baseline (AdamW + cosine LR + warmup + gradient clipping), distilled from upstream `trainer/train_pretrain.py` without its CUDA-only logic
- `README.md`: size presets, run commands and expected output, upstream-comparison method (this file)

## Model sizes (aligned with upstream)

| Preset | hidden | layers | params (measured) | usage |
|---|---|---|---|---|
| tiny | 384 | 6 | 13,522,368 (~13.5M) | fast iteration / equivalence tests |
| small (default) | 512 | 8 | 30,025,216 (30.0M total, 26.7M non-embedding — upstream's "26M") | tutorial main line, same size as upstream MiniMind2-Small |
| base | 768 | 8 | 63,912,192 (~64M) | same size as upstream minimind-3, for enlarged-shape observation |

(tied embeddings included; vocab fixed at 6400. Verified by `tests/test_model.py::test_param_counts_match_readme_table`.)

## Data source: the official MiniMind dataset

Training data is the official dataset published on HuggingFace,
[jingyaogong/minimind_dataset](https://huggingface.co/datasets/jingyaogong/minimind_dataset) (Apache-2.0 / CC-BY-NC-2.0) — the same corpus upstream trains on, so results are directly comparable:

| File | Use | Size | Notes |
|---|---|---|---|
| `pretrain_t2t_mini.jsonl` | **pretraining (default)** | ~1.2GB, 1,270,238 samples | `{"text": ...}` lines, straight to next-token prediction |
| `pretrain_t2t.jsonl` | pretraining (full) | ~8.3GB | full mainline scale, as needed |
| `sft_t2t_mini.jsonl` / `sft_t2t.jsonl` | SFT (later phase) | 1.7GB / 14GB | multi-turn chat format, optional later in the tutorial |

Data format (one JSON per line):

```json
{"text": "如何才能摆脱拖延症？治愈拖延症并不容易，但以下建议可能有所帮助。"}
```

Downloading (with `HF_ENDPOINT=https://hf-mirror.com` mirror support):

```bash
# Option 1: huggingface-cli (recommended, resumable)
hf download jingyaogong/minimind_dataset \
  --repo-type dataset --include "pretrain_t2t_mini.jsonl" --local-dir data/
# Option 2: direct link (mirror)
curl -L -C - -o data/pretrain_t2t_mini.jsonl \
  https://hf-mirror.com/datasets/jingyaogong/minimind_dataset/resolve/main/pretrain_t2t_mini.jsonl
```

`data/` is gitignored — download at runtime. The pipeline (`model/dataset.py`) only requires the file to exist; init scans line offsets once (no full-file RAM cost).

## Tokenizer: reuse the official MiniMind tokenizer

No tokenizer retraining: use the official MiniMind vocab (6400 entries, from the `jingyaogong/minimind-3` repo's `tokenizer.json`). Why:

- once the vocab or segmentation rules change, compatibility with upstream data formats and the community ecosystem drops;
- a small vocab keeps embedding/output layer parameter share low, which suits this tutorial's model sizes;
- the data side needs zero format conversion: `{"text": ...}` lines from `pretrain_t2t.jsonl` tokenize directly.

## The single-process baseline (`baseline.py`)

`baseline.py` is the tutorial's training-semantics anchor, distilled from upstream `trainer/train_pretrain.py`:

| Aspect | Behavior | Source |
|---|---|---|
| Optimizer | AdamW, lr `5e-4` | upstream defaults |
| LR schedule | cosine: `0.1 + 0.45·(1+cos)` × lr, optional linear warmup (`--warmup-ratio`), 1-based steps | upstream `trainer_utils.get_lr` (verbatim math) |
| Gradient clip | global L2 norm ≤ 1.0 (`--grad-clip`) | upstream default |
| Precision | fp32 default (deterministic); `--dtype bf16/fp16` autocast on CUDA only | upstream keeps model fp32 + autocast |
| Loss | the model's internal shift (`logits[..., :-1]` vs `labels[1:]`), CE with `ignore_index=-100`; MoE `aux_loss` added when enabled | upstream `MiniMindForCausalLM.forward` |
| Data order | per-epoch `randperm(len)` seeded by `(seed, epoch)`, sharded by `(rank, world_size)` | upstream reshuffles per epoch; the sharding is this repo's addition for DP |

Upstream features **deliberately not copied**: CUDA/NCCL init (`init_process_group("nccl")` hardwires the L1 CPU/gloo tier), fp16 GradScaler bookkeeping (fp32 is the equivalence baseline; bf16 experiments are labeled and use relaxed tolerances), checkpoint-resume machinery (out of M1 scope), wandb/swanlab logging (loss curve goes to JSON/CSV instead).

> **Dependency boundary (per project decisions)**: model code is vendored from upstream `jingyaogong/minimind/model/` (Apache-2.0); `dataset.py` / `baseline.py` / the distributed chapters are written in this repo (upstream `trainer/` supports CUDA + DDP only, incompatible with this tutorial's CPU/gloo three-tier strategy, and upstream has no TP/PP/ZeRO content); dataset and tokenizer are upstream official releases.

## Run the baseline

```bash
# prerequisites: python 3.10+ with torch + transformers (see root requirements.txt),
# and data/pretrain_t2t_mini.jsonl downloaded (commands above)

# quick run: 50 optimizer steps of the tiny preset, loss curve → out/baseline/
python model/baseline.py --steps 50 --size tiny

# deterministic self-check: same seed twice, curves must be step-identical
python model/baseline.py --steps 50 --size tiny --determinism-selfcheck

# other presets / the upstream-style seq len
python model/baseline.py --steps 100 --size small --max-length 340
python model/baseline.py --epochs 2 --size tiny --warmup-ratio 0.05

# equivalence tests + golden archive (see tests/README.md)
python -m pytest tests/
```

Expected output (excerpt, tiny preset, CPU, 50 steps):

```
[baseline] size=tiny(13.52M params) samples=1270238 batch_size=8 steps=50 device=cpu dtype=fp32 seed=42
[baseline] step 10/50 loss=8.2472 gnorm=1.2345 lr=5.00e-04 (55.2s)
[baseline] step 20/50 loss=7.7119 gnorm=1.1012 lr=4.96e-04 (110.4s)
...
[baseline] step 50/50 loss=6.9415 gnorm=0.9233 lr=4.61e-04 (275.8s)
[baseline] wrote out/baseline/loss_curve.tiny.seed42.json/.csv (50 steps)
```

The loss starts at ≈ ln(6400) ≈ 8.76 (uniform over the vocab at random init) and falls steadily from the first steps. The curve files carry per-step `loss`, `grad_norm`, `aux_loss`, `lr`, `epoch`:

```json
[{"step": 1, "loss": 8.772333145141602, "grad_norm": 17.71322250366211, "aux_loss": 0.0, "lr": 5e-05, "epoch": 0}, ...]
```

> Loss magnitudes depend on `--size` and `--max-length`; the numbers above are from the tiny preset at `max_length=512`. This run is CPU-only — it demonstrates the pipeline, not throughput (tutorial performance observations use enlarged shapes in later chapters).

## Comparing with upstream training logs

Because model, data, tokenizer, and now the LR schedule/clip semantics are identical to upstream `trainer/train_pretrain.py` (fp32 + no accumulation + batch_size aligned), a short baseline run's loss trajectory is directly comparable to an upstream run at the same config:

1. run upstream: `python trainer/train_pretrain.py --epochs 1 --batch_size 8 --learning_rate 5e-4 --hidden_size 384 --num_hidden_layers 6 --max_seq_len 340 --dtype bfloat16` (CUDA required) — note upstream logs `loss` every `--log_interval 100` steps;
2. run here: `python model/baseline.py --steps 300 --size tiny --max-length 340`;
3. compare step-wise loss values: both start ≈ 8.7 and follow the same descent shape; exact equality is **not** expected across precision paths (upstream defaults to bf16 autocast + GradScaler; this baseline's equivalence contract is fp32 — see `tests/README.md`). What must match exactly is *this repo's* fp32 baseline against every `parallel/` implementation under fixed seeds.

## How parallel/ integrates with model/ (the integration contract)

`model/` (the upstream model) is the **single model implementation reused by every parallel chapter**; the division of labor is fixed:

1. **`model/` only does single-process work**: the upstream model itself has zero distributed dependencies (verified: `DistributedDataParallel(MiniMindForCausalLM(cfg))` wraps and backprops cleanly); stable entry points (`MiniMindConfig` / `MiniMindForCausalLM` / AutoTokenizer loading);
2. **`parallel/*` only writes distributed logic**: each chapter imports the upstream model and `model/dataset.py` and adds only parallelism-related pieces (sharding, communication, scheduling) — never copying or modifying the upstream model code; the sharded data order comes from `model/dataset.py::shard_permutation(seed, epoch, rank, world_size)`;
3. **`tests/` glues it together**: under a fixed seed the single-process baseline produces golden values (loss sequence / gradient norms / parameter snapshots, `tests/equivalence.py::run_baseline` + `tests/golden/baseline.json`) that every `parallel/*` chapter is compared against — silent deviation never tolerated;
4. **TP/PP insertion points are verified to work** (no upstream changes needed):
   - TP: attention & FFN linear layers follow standard names (`q_proj/k_proj/v_proj/o_proj`, `gate_proj/up_proj/down_proj`) — replace by direct instance substitution (plain attribute assignment of an `nn.Linear`);
   - PP: `model.model.layers` is a standard `nn.ModuleList`; slice by layer index across ranks, with `embed_tokens` at the head and `norm + lm_head` at the tail.

Runtime view: `model/baseline.py` produces the baseline → `parallel/<chapter>/train.py` launches under `torchrun`, loading the same model and data → `tests/` asserts step-by-step numerical equality.
