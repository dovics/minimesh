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

Sizes are pinned to upstream's mainline (MiniMind2-Small, 26M: `hidden=512, layers=8, vocab=6400`, plus a smaller `hidden=384, layers=6 ≈13M` for fast iteration), covering this tutorial's 10M–50M range.

## Contents

- `model/`: the vendored upstream model code (`model_minimind.py`: MiniMindConfig + MiniMindForCausalLM, RoPE + RMSNorm + SwiGLU + GQA, Qwen3-style layer naming) + the official tokenizer (`tokenizer.json` / `tokenizer_config.json`)
- `baseline.py` (to come): the single-process training baseline (AdamW + cosine LR + warmup + gradient clipping), distilled from upstream `trainer/train_pretrain.py` without its CUDA-only logic
- `README.md`: architecture walkthrough, hyperparameter table, run commands and expected output

## How parallel/ integrates with model/ (the integration contract)

`model/` (the upstream model) is the **single model implementation reused by every parallel chapter**; the division of labor is fixed:

1. **`model/` only does single-process work**: the upstream model itself has zero distributed dependencies (verified: `DistributedDataParallel(MiniMindForCausalLM(cfg))` wraps and backprops cleanly); stable entry points (`MiniMindConfig` / `MiniMindForCausalLM` / AutoTokenizer loading);
2. **`parallel/*` only writes distributed logic**: each chapter imports the upstream model and data pipeline and adds only parallelism-related pieces (sharding, communication, scheduling) — never copying or modifying the upstream model code;
3. **`tests/` glues it together**: under a fixed seed the single-process baseline produces golden values (loss sequence / gradient norms) that every `parallel/*` chapter is compared against — silent deviation never tolerated;
4. **TP/PP insertion points are verified to work** (no upstream changes needed):
   - TP: attention & FFN linear layers follow standard names (`q_proj/k_proj/v_proj/o_proj`, `gate_proj/up_proj/down_proj`) — replace by direct instance substitution (plain attribute assignment of an `nn.Linear`);
   - PP: `model.model.layers` is a standard `nn.ModuleList`; slice by layer index across ranks, with `embed_tokens` at the head and `norm + lm_head` at the tail.

Runtime view: `model/train.py` produces the baseline → `parallel/data_parallel/train.py` (or tp/pp) launches under `torchrun`, loading the same model and data → `tests/` asserts step-by-step numerical equality.

## Model sizes (aligned with upstream)

| Preset | hidden | layers | params | usage |
|---|---|---|---|---|
| small (default) | 512 | 8 | ~26M | tutorial main line, same size as upstream MiniMind2-Small |
| tiny | 384 | 6 | ~13M | fast iteration / equivalence tests |
| base | 768 | 8 | ~64M | same size as upstream minimind-3, for enlarged-shape observation |

(measured parameter counts, tied embeddings included; vocab fixed at 6400.)

## Data source: the official MiniMind dataset

Training data is the official dataset published on HuggingFace,
[jingyaogong/minimind_dataset](https://huggingface.co/datasets/jingyaogong/minimind_dataset) (Apache-2.0 / CC-BY-NC-2.0) — the same corpus upstream trains on, so results are directly comparable:

| File | Use | Size | Notes |
|---|---|---|---|
| `pretrain_t2t_mini.jsonl` | **pretraining (default)** | ~1.2GB | text → next-token format, first choice for quick reproduction |
| `pretrain_t2t.jsonl` | pretraining (full) | ~8.3GB | full mainline scale, as needed |
| `sft_t2t_mini.jsonl` / `sft_t2t.jsonl` | SFT (later phase) | 1.7GB / 14GB | multi-turn chat format, optional later in the tutorial |

Pretraining data format (one JSON per line, straight to next-token prediction):

```json
{"text": "如何才能摆脱拖延症？治愈拖延症并不容易，但以下建议可能有所帮助。"}
```

Downloading (with `HF_ENDPOINT=https://hf-mirror.com` mirror support):

```bash
# Option 1: huggingface-cli (recommended, resumable)
hf download jingyaogong/minimind_dataset \
  --repo-type dataset --include "pretrain_t2t_mini.jsonl" --local-dir data/
# Option 2: direct link
curl -L -C - -o data/pretrain_t2t_mini.jsonl \
  https://hf-mirror.com/datasets/jingyaogong/minimind_dataset/resolve/main/pretrain_t2t_mini.jsonl
```

## Tokenizer: reuse the official MiniMind tokenizer

No tokenizer retraining: use the official MiniMind vocab (6400 entries, from the `jingyaogong/minimind-3` repo's `tokenizer.json`). Why:

- once the vocab or segmentation rules change, compatibility with upstream data formats and the community ecosystem drops;
- a small vocab keeps embedding/output layer parameter share low, which suits this tutorial's model sizes;
- the data side needs zero format conversion: `{"text": ...}` lines from `pretrain_t2t.jsonl` tokenize directly.

> **Dependency boundary (per project decisions)**: model code is vendored from upstream `jingyaogong/minimind/model/` (Apache-2.0); the distributed baseline training code is written here (upstream `trainer/` supports CUDA + DDP only, incompatible with this tutorial's CPU/gloo three-tier strategy, and upstream has no TP/PP/ZeRO content); dataset and tokenizer are upstream official releases.

This directory currently holds the vendored upstream model plus placeholders (`baseline.py` ships together with the data pipeline).
