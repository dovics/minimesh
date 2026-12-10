"""The single-process training baseline (`model/baseline.py`).

Distilled from upstream ``trainer/train_pretrain.py`` (pinned commit, see
``VENDORED.md``) with the same *training semantics* — AdamW, the same cosine
LR schedule with warmup, gradient clipping, per-epoch reshuffle over the same
official dataset — but rewritten for this tutorial:

- upstream hardwires CUDA+NCCL (``init_process_group("nccl")``,
  ``torch.cuda.amp.GradScaler``), which breaks the L1 CPU/gloo tier; here CPU
  (gloo/L1) and CUDA (L2) are both supported, and fp32 is the default so the
  baseline itself is bit-reproducible;
- upstream keeps the model in fp32 with an optional bf16/fp16 autocast plus a
  GradScaler; the baseline keeps that behavior (``--dtype``), while everything
  equivalence-related (tests, golden values) is defined in fp32;
- the step function is factored into :func:`train_step`, shaped like what the
  ``parallel/`` chapters implement (they only add gradient synchronization
  around backward/step), so equivalence tests can drive both the baseline and
  a parallel implementation through the same interface.

Run (see ``model/README.md``)::

    python model/baseline.py --steps 50 --size tiny
    python model/baseline.py --steps 50 --size tiny --determinism-selfcheck
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import optim
from transformers import AutoTokenizer

# Allow `python model/baseline.py` as well as `python -m model.baseline`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.dataset import PretrainDataset, build_dataloader
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from tests.utils import set_seed

# Model presets aligned with upstream (model/README.md); vocab fixed at 6400.
MODEL_SIZES = {
    "tiny": dict(hidden_size=384, num_hidden_layers=6),   # ~13M
    "small": dict(hidden_size=512, num_hidden_layers=8),  # ~26M (upstream mainline)
    "base": dict(hidden_size=768, num_hidden_layers=8),   # ~64M (minimind-3 scale)
}


@dataclass
class BaselineConfig:
    """All knobs of a baseline run. ``seed`` pins everything: init, shuffle,
    dropout (upstream default 0.0), and data order."""

    size: str = "tiny"
    batch_size: int = 8
    max_length: int = 512
    lr: float = 5e-4
    warmup_ratio: float = 0.0
    grad_clip: float = 1.0
    seed: int = 42
    steps: int = 0            # 0 → one pass over the dataset (× epochs)
    epochs: int = 1
    device: str = "cpu"
    dtype: str = "fp32"       # fp32 (default, deterministic) | bf16 | fp16 (CUDA only)
    data_path: str = "data/pretrain_t2t_mini.jsonl"
    out_dir: str = "out/baseline"
    num_workers: int = 0      # 0 keeps sampling deterministic by construction


def resolve_device_dtype(cfg: BaselineConfig) -> tuple[str, torch.dtype | None]:
    """Device + autocast dtype. Mixed precision only on CUDA; CPU stays fp32
    (CPU autocast is neither the tutorial's target nor reliably deterministic).
    Returns ``(device, amp_dtype)``; ``amp_dtype=None`` means pure fp32."""
    device = cfg.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    if device.startswith("cuda"):
        return device, {"bf16": torch.bfloat16, "fp16": torch.float16}.get(cfg.dtype)
    return device, None


def build_everything(cfg: BaselineConfig, *, for_train: bool = True):
    """Model + tokenizer + dataset from ``cfg`` — the setup both baseline runs
    and equivalence tests call (identical setup code is the first guarantee of
    identical numbers). Returns ``(model, tokenizer, dataset, device, amp_dtype)``.
    """
    tokenizer = AutoTokenizer.from_pretrained(Path(__file__).parent)
    model = MiniMindForCausalLM(MiniMindConfig(**MODEL_SIZES[cfg.size]))
    dataset = PretrainDataset(cfg.data_path, tokenizer, max_length=cfg.max_length)
    device, amp_dtype = resolve_device_dtype(cfg)
    if for_train:
        model.to(device)
        model.train()
    return model, tokenizer, dataset, device, amp_dtype


def train_step(model, optimizer, input_ids, labels, *, grad_clip: float, amp_dtype: torch.dtype | None = None) -> dict:
    """One optimizer step; returns the metrics logged for this step.

    Deliberately shaped like what the ``parallel/`` chapters implement (the
    only distributed-specific part they add is gradient synchronization
    around ``backward``/``step``), so equivalence tests drive both the
    baseline and a parallel implementation through this same interface.
    """
    device = next(model.parameters()).device
    input_ids, labels = input_ids.to(device), labels.to(device)
    # amp_dtype=None → pure fp32 (the deterministic default).
    with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
        result = model(input_ids, labels=labels)
        loss = result.loss + (result.aux_loss if result.aux_loss is not None else 0.0)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {"loss": float(loss.detach()), "grad_norm": float(grad_norm), "aux_loss": float(result.aux_loss.detach())}


def train(cfg: BaselineConfig) -> list[dict]:
    """Run the baseline training loop; returns per-step records (also written
    to ``<out_dir>/loss_curve.<size>.<seed>.json/.csv``)."""
    set_seed(cfg.seed)
    model, tokenizer, dataset, device, amp_dtype = build_everything(cfg)

    steps_total = cfg.steps if cfg.steps > 0 else (len(dataset) // cfg.batch_size) * cfg.epochs
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr)

    # ---- LR schedule: the upstream trainer_utils.get_lr formula, verbatim ----
    warmup = max(1, int(cfg.warmup_ratio * steps_total)) if cfg.warmup_ratio > 0 else 0

    def lr_at(step: int) -> float:  # step is 1-based, matching upstream
        if warmup > 0 and step <= warmup:
            return cfg.lr * step / warmup
        angle = math.pi * (step - warmup) / max(1, steps_total - warmup)
        return cfg.lr * (0.1 + 0.45 * (1 + math.cos(angle)))

    print(
        f"[baseline] size={cfg.size}({sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params) "
        f"samples={len(dataset)} batch_size={cfg.batch_size} steps={steps_total} "
        f"device={device} dtype={cfg.dtype} seed={cfg.seed}"
    )

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    t0 = time.perf_counter()
    step = 0
    done = False
    for epoch in range(cfg.epochs):
        if done:
            break
        loader = build_dataloader(
            dataset, batch_size=cfg.batch_size, seed=cfg.seed, epoch=epoch, num_workers=cfg.num_workers
        )
        for input_ids, labels in loader:
            step += 1
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step)
            metrics = train_step(model, optimizer, input_ids, labels, grad_clip=cfg.grad_clip, amp_dtype=amp_dtype)
            metrics.update(step=step, epoch=epoch, lr=optimizer.param_groups[0]["lr"])
            records.append(metrics)
            if step % 10 == 0 or step == steps_total:
                elapsed = time.perf_counter() - t0
                print(
                    f"[baseline] step {step}/{steps_total} loss={metrics['loss']:.4f} "
                    f"gnorm={metrics['grad_norm']:.4f} lr={metrics['lr']:.2e} ({elapsed:.1f}s)"
                )
            if step >= steps_total:
                done = True
                break

    # ---- persist the loss curve (JSON + CSV) ----
    tag = f"{cfg.size}.seed{cfg.seed}"
    (out_dir / f"loss_curve.{tag}.json").write_text(json.dumps(records, indent=2))
    with open(out_dir / f"loss_curve.{tag}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"[baseline] wrote {out_dir}/loss_curve.{tag}.json/.csv ({len(records)} steps)")
    return records


def determinism_selfcheck(cfg: BaselineConfig, runs: int = 2) -> bool:
    """Run the same (seed, data, config) twice; the loss curves must match
    step-for-step — the project's determinism guarantee for the baseline."""
    curves = [train(cfg) for _ in range(runs)]
    ok = len(curves[0]) == len(curves[1]) and all(
        a["loss"] == b["loss"] and a["grad_norm"] == b["grad_norm"]
        for a, b in zip(curves[0], curves[1])
    )
    print(f"[selfcheck] deterministic across {runs} runs: {'PASS' if ok else 'FAIL'}")
    if not ok:
        for i, (a, b) in enumerate(zip(curves[0], curves[1])):
            if a["loss"] != b["loss"] or a["grad_norm"] != b["grad_norm"]:
                print(f"  first divergence at step {i + 1}: {a} vs {b}")
                break
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description="minimesh single-process baseline")
    parser.add_argument("--size", choices=list(MODEL_SIZES), default="tiny")
    parser.add_argument("--sizes", nargs="*", choices=list(MODEL_SIZES), help="run several sizes in one go")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=0, help="0 → one pass over the dataset")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="fp32")
    parser.add_argument("--data-path", default="data/pretrain_t2t_mini.jsonl")
    parser.add_argument("--out-dir", default="out/baseline")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--determinism-selfcheck", action="store_true",
        help="run twice with the same seed and assert step-identical curves",
    )
    args = parser.parse_args()

    sizes = args.sizes or [args.size]
    for size in sizes:
        cfg = BaselineConfig(
            size=size,
            batch_size=args.batch_size,
            max_length=args.max_length,
            lr=args.lr,
            warmup_ratio=args.warmup_ratio,
            grad_clip=args.grad_clip,
            seed=args.seed,
            steps=args.steps,
            epochs=args.epochs,
            device=args.device,
            dtype=args.dtype,
            data_path=args.data_path,
            out_dir=args.out_dir,
            num_workers=args.num_workers,
        )
        if args.determinism_selfcheck:
            if not determinism_selfcheck(cfg):
                raise SystemExit(1)
        else:
            train(cfg)


if __name__ == "__main__":
    main()
