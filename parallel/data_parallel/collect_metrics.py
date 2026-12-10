"""Collect the DP comparison data (comms per mode).

The mechanism-visualization deliverable of chapter M2: one command, one JSON
with per-mode wire traffic under identical (seed, model, batch, steps) — the
data behind the chapter READMEs' communication comparison tables. The
*ratios* between modes are the tutorial's point, not absolute numbers.

Run (L1, CPU/gloo)::

    .venv/bin/python parallel/data_parallel/collect_metrics.py --steps 3 --size small

L2 (CUDA/NCCL): the same command on a GPU box; memory comparison via
``torch.cuda.max_memory_allocated`` is added when that tier is exercised
(docs/ + verification checklist in deploy/).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# torchrun / direct execution: repo root first on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPO = Path(__file__).resolve().parents[2]

CHAPTERS = {
    "naive": ("parallel/data_parallel/01_naive/naive_dp.py", "dp_ch01_naive_dp", 29731),
    "ddp": ("parallel/data_parallel/02_ddp/train.py", "dp_ch02_ddp_train", 29732),
    "zero1": ("parallel/data_parallel/03_zero1/train.py", "dp_ch03_zero1_train", 29733),
    "fsdp": ("parallel/data_parallel/04_fsdp/train.py", "dp_ch04_fsdp_train", 29734),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="DP chapters: comms/memory comparison data")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--size", default="small", help="model preset (small = 30M mainline)")
    parser.add_argument("--batch-size", type=int, default=2, help="per-rank batch size")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="out/m2/comms_comparison.json")
    args = parser.parse_args()

    from parallel.data_parallel.common import spawn_dp

    results = {}
    for mode, (rel, mod, port) in CHAPTERS.items():
        print(f"[collect] {mode} ...", flush=True)
        res = spawn_dp(rel, mod, "run_metered", world_size=args.world_size, port=port,
                       entry_kwargs=dict(steps=args.steps, size=args.size,
                                         batch_size=args.batch_size,
                                         max_length=args.max_length, seed=args.seed))
        m = res[0]["meter"]
        results[mode] = {
            "steps": args.steps, "world_size": args.world_size, "size": args.size,
            "max_length": args.max_length, "batch_size": args.batch_size, "seed": args.seed,
            "meter": m,
        }
        print(f"[collect]   total={m['total_bytes'] / 1e6:.2f} MB "
              + " ".join(f"{op}={s['bytes'] / 1e6:.1f}MB" for op, s in m["ops"].items()), flush=True)

    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"[collect] wrote {out}")


if __name__ == "__main__":
    main()
