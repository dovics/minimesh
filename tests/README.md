# tests/ — the numerical-equivalence harness

The project's hard rule (see [`../AGENTS.md`](../AGENTS.md)): **every parallel
implementation must match the single-process baseline step for step under a
fixed seed — silent deviation is never tolerated.** This directory holds the
tooling that enforces it, reused unchanged by every later chapter (DP/TP/PP/3D).

## What lives here

| File | Contents |
|---|---|
| `utils.py` | `set_seed(seed)` — the only sanctioned way to seed (python/numpy/torch/cuda); bare `torch.manual_seed` in business code is banned |
| `equivalence.py` | the harness: `run_baseline` (reference runs), `fixed_batches` (identical fixed token batches), `compare_runs` (stepwise comparator), `param_snapshot` / `grad_norms`, tolerance policy |
| `golden/baseline.json` | committed golden archive: tiny preset, seed 42, 3 steps of (loss, grad_norm) — a tripwire against accidental drift |
| `test_model.py` | model integrity: exact parameter counts per preset, forward/backward without NaN on CPU, one real-data optimizer step |
| `test_dataset.py` | data determinism: tokenization layout ([bos]/[eos]/pad/-100), permutation sharding partitions ranks exactly, loader reproducibility |
| `test_equivalence.py` | harness self-tests: baseline determinism, comparator catches deviations, golden values still match |

## The tolerance policy

| dtype | atol | rtol | notes |
|---|---|---|---|
| fp32 | `1e-6` | `1e-5` | strict — this is the equivalence contract |
| bf16 | `2e-2` | `2e-2` | relaxed, and the run must be labeled bf16 |

## How a parallel chapter uses it

```python
from tests.equivalence import compare_runs, run_baseline

# reference: the single-process baseline, same seed & fixed texts
base = run_baseline(steps=6, seed=42, texts=TEXTS, batch_size=2, max_length=128)

# candidate: your parallel implementation, same seed & texts
mine = run_mine(steps=6, seed=42, texts=TEXTS, batch_size=2, max_length=128)

compare_runs(base, mine)   # raises AssertionError naming step/parameter/max-diff
```

`run_baseline` regenerates the baseline in-process from the same code under
test — the golden file is only a tripwire, so the archive can never drift from
the code that defines it. `compare_runs` checks, per step: loss, global
grad-norm, per-parameter gradient norms, and full parameter snapshots.

## Golden archive maintenance

`tests/golden/baseline.json` pins (tiny, seed 42, batch 2, max_length 128):
step → loss + grad_norm. If an **intentional** change (upstream model
re-snapshot, torch upgrade) moves the values:

1. verify the change is expected and isolated (run the full suite, read the diff);
2. regenerate: `python -c "from tests.test_equivalence import _golden_payload; import json, pathlib; pathlib.Path('tests/golden/baseline.json').write_text(json.dumps(_golden_payload(), indent=2) + '\n')"`
3. commit with a message explaining the cause (e.g. `regen golden: vendored model @ <new-sha>`).

A failure of `test_golden_values` without an intentional change means
**nondeterminism has crept in** — treat it as a bug, not a number to update.

## Running

```bash
python -m pytest tests/ -v              # everything (~7 min CPU: param counts + real-data tests)
python -m pytest tests/test_dataset.py  # fast subset (no full training)
```

The real-data tests auto-skip when `data/pretrain_t2t_mini.jsonl` is absent
(it is gitignored; see `model/README.md` for the download commands).
