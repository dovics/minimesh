# Vendored upstream code inventory

Upstream code and resources this repository embeds directly, how each is referenced, and how to sync.

## model/ — MiniMind model code (upstream jingyaogong/minimind)

- **Source**: https://github.com/jingyaogong/minimind (Apache-2.0, see `model/LICENSE.minimind`)
- **Upstream commit**: `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98` (master, 2026-11-26)
- **Embedded files** (byte-for-byte identical to upstream, SHA-256 verified):
  - `model_minimind.py` — MiniMindConfig / MiniMindForCausalLM / RMSNorm / RoPE / GQA / SwiGLU / MoE
  - `model_lora.py` — LoRA layer definitions
  - `__init__.py`, `tokenizer.json`, `tokenizer_config.json` — the official tokenizer (6400 vocab)
- **Added locally**: `README.md` (integration contract & size presets), `LICENSE.minimind` (copy of upstream license)
- **Local modifications**: none (kept identical to upstream for clean diffs and syncing)

### Why a vendored snapshot instead of git submodule / pip

| Option | Used? | Why |
|------|---------|------|
| **Vendored snapshot + VENDORED.md pin** | ✅ current | clone-and-go, zero network dependency (friendly to K8s container builds / offline environments); the tutorial treats the model as read-only and rarely follows upstream churn |
| git submodule | ❌ | requires an extra `--recurse-submodules` after clone; CI/container builds trip over empty dirs; direct GitHub access is unreliable in this tutorial's target environments (inside K8s clusters, offline builds) |
| pip dependency | ❌ | upstream is not a pip package; packaging it ourselves means maintaining a private fork |
| git subtree | optional upgrade | equivalent to vendoring with more standard sync (`git subtree pull`); currently a snapshot + this file pins the upstream commit — sync methods below |

### How to sync

When upstream updates (either method):

```bash
# Method A (current): re-snapshot
# 1. Download the upstream model/ at the pinned commit, overwrite model/
#    (keep the local README.md and LICENSE.minimind)
# 2. Re-verify SHA-256 hashes, update the "upstream commit" above
# 3. Confirm with git diff that nothing unexpected changed, then commit

# Method B (upgrade to subtree; requires upstream reachability):
git remote add minimind https://github.com/jingyaogong/minimind.git
git fetch minimind master
git subtree pull --prefix=model minimind master --squash
```

## Other upstream directories: why not embedded

| Upstream dir/file | Embedded? | Why |
|---|---|---|
| `dataset/lm_dataset.py` (260 lines; Pretrain/SFT/DPO/RLAIF/AgentRL dataset classes) | ❌ | depends on the heavy HuggingFace `datasets` library, and its SFT/DPO preprocessing is coupled to the upstream chat template; the equivalence comparison only needs the simple "`{"text": ...}` → tokenize → next-token" pipeline, written by hand in `model/dataset.py` (~90 lines, semantics aligned with the upstream `PretrainDataset`) — more transparent and easier to instrument with per-chapter metrics |
| `trainer/` (pretrain/SFT/DPO/GRPO/PPO training scripts, ~1800 lines) | ❌ | hardwired to CUDA + NCCL (incompatible with the L1 CPU/gloo tier); upstream has no TP/PP content beyond DDP anyway — that is exactly this tutorial's self-written core |
| `scripts/`, `eval_llm.py` (API server, web demo, eval tools) | ❌ | inference/demo tooling, unrelated to a distributed-training tutorial |
| `images/`, `CODE_OF_CONDUCT.md`, `README*` | ❌ | upstream promo/image assets, not code |
| pretraining corpus `pretrain_t2t_mini.jsonl` (~1.2GB) | ❌ not committed | large, and data rather than code: downloaded at runtime into `data/` per the commands in `model/README.md` (excluded via .gitignore) |

Principle: **vendor only the code that training actually imports**; data, preprocessing, and inference tooling are referenced at runtime (downloads / docs pointing upstream) so this repo never becomes an upstream mirror.
