"""Shared plumbing for the data-parallel chapters.

Deliberately thin — each chapter writes its own training loop so the
mechanism stays visible. Only what every chapter would otherwise copy:

- :func:`dp_init` / :func:`dp_logger` — process-group setup from torchrun's
  env and a rank-0-only logger;
- :func:`seed_rank` — rank-offsetted seeding through the repo-wide
  :func:`tests.utils.set_seed`;
- :class:`CommsMeter` — the mechanism-visualization counter: it wraps the
  module-level collectives in ``torch.distributed`` and counts the raw wire
  bytes each rank puts on the wire, per op. Works for the hand-written
  chapters *and* for FSDP2, whose ``fully_shard`` internals call
  ``dist.all_gather_single`` / ``dist.reduce_scatter_single`` (verified on
  torch 2.15 — see ``tests/test_dp_metrics.py``);
- :func:`spawn_dp` — the mp.spawn runner every chapter's test and fallback
  launcher uses (torchrun is the primary entry; see each README).
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import sys
from dataclasses import dataclass, field
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# Allow both `python -m parallel.data_parallel...` and direct script runs.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.baseline import MODEL_SIZES, BaselineConfig, build_everything  # noqa: E402,F401
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402,F401
from tests.utils import set_seed  # noqa: F401  (re-exported for chapters)

DTYPE_BYTES = {torch.float32: 4, torch.float64: 8, torch.float16: 2, torch.bfloat16: 2}

# The module-level collectives CommsMeter wraps.
_WRAPPED_OPS = (
    "all_reduce", "all_gather_into_tensor", "reduce_scatter_tensor",
    "broadcast", "all_gather_single", "reduce_scatter_single",
    "all_gather", "reduce_scatter", "reduce",
)


# --------------------------------------------------------------------- setup


def dp_init() -> tuple[int, int, str]:
    """Init the process group from torchrun's env vars (the L1/L2 entry).

    Backend: nccl when a CUDA device is visible for this rank, else gloo —
    so the same command runs on L1 (CPU containers) and L2 (GPU nodes).
    """
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    backend = "nccl" if (torch.cuda.is_available() and local_rank < torch.cuda.device_count()) else "gloo"
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size,
                            timeout=_dt.timedelta(minutes=30))
    return rank, world_size, backend


def dp_logger(rank: int):
    """A logger that only speaks on rank 0 (torchrun interleaves stdout)."""

    def log(msg: str) -> None:
        if rank == 0:
            print(f"[{_dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    return log


def seed_rank(seed: int, rank: int) -> None:
    """Rank-offsetted seeding via the repo-wide ``set_seed``. Model init is
    made identical by an explicit broadcast (not by the seed) — that is the
    robust cluster contract; the offset only decorrelates any residual
    per-rank RNG use (dropout is 0.0 upstream, so normally none)."""
    from tests.utils import set_seed

    set_seed(seed + rank)


def dp_build_model(cfg: BaselineConfig):
    """The vendored MiniMind built exactly like ``model.baseline`` does."""
    model, _tokenizer, _dataset, device, amp_dtype = build_everything(cfg)
    return model, device, amp_dtype


def model_numel(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def metered_entry(run_fn, rank: int, world_size: int, **kwargs):
    """Run a chapter's ``run_*`` with a CommsMeter installed; returns
    ``{"records": [...], "meter": {...}}`` — the shape the mechanism-
    visualization tests (and the torchrun mains) consume."""
    meter = CommsMeter(rank=rank)
    meter.install()
    records = run_fn(rank=rank, world_size=world_size, log=dp_logger(rank), **kwargs)
    meter.uninstall()
    return {"records": records, "meter": meter.as_dict()}


def meter_summary(meter_dict: dict, title: str = "") -> str:
    """Render an ``as_dict`` meter snapshot as the one-line-per-op summary."""
    lines = [f"[comms] {title} total={meter_dict['total_bytes'] / 1e6:.2f} MB"]
    for op, s in meter_dict["ops"].items():
        lines.append(f"[comms]   {op:26s} x{s['count']:<5d} {s['bytes'] / 1e6:10.2f} MB")
    return "\n".join(lines)


# ------------------------------------------------------------------- meter --


@dataclass
class _OpStat:
    count: int = 0
    bytes: int = 0


@dataclass
class CommsMeter:
    """Wire-byte counter for the collectives of one training run.

    Counts the *raw message volume each rank puts on the wire* per call
    (allreduce: the full tensor; reduce_scatter / all_gather: the shard).
    Algorithm-level factors (ring allreduce moving 2·(W-1)/W per rank, etc.)
    are a README topic — the counter stays implementation-agnostic.

    Mechanism: wrapping the module-level functions in ``torch.distributed``
    after ``init_process_group``. FSDP2 routes through the same functions
    (``all_gather_single`` / ``reduce_scatter_single``), so one meter covers
    naive DP, DDP bookkeeping, ZeRO-1 and FSDP2 alike.
    """

    rank: int = 0
    stats: dict[str, _OpStat] = field(default_factory=dict)            # op → stat
    detail: dict[tuple, int] = field(default_factory=dict)             # (op, numel, dtype) → count
    _originals: dict[str, object] = field(default_factory=dict)

    def install(self) -> None:
        for op in _WRAPPED_OPS:
            original = getattr(dist, op, None)
            if original is None:
                continue
            self._originals.setdefault(op, original)

            def make_wrapper(orig, op):
                def wrapper(*args, **kwargs):
                    self._count(op, args, kwargs)
                    return orig(*args, **kwargs)

                return wrapper

            setattr(dist, op, make_wrapper(original, op))

    def uninstall(self) -> None:
        for op, original in self._originals.items():
            setattr(dist, op, original)
        self._originals.clear()

    def _count(self, op: str, args: tuple, kwargs: dict) -> None:
        try:
            if op in ("all_reduce", "broadcast"):
                t = args[0] if args else kwargs.get("tensor")
            elif op in ("all_gather_into_tensor", "all_gather_single",
                        "reduce_scatter_tensor", "reduce_scatter_single"):
                # wire input = the local shard (arg 1 in both positional styles)
                t = args[1] if len(args) > 1 else kwargs.get("input", kwargs.get("input_tensor"))
            elif op in ("all_gather", "reduce_scatter"):  # legacy list forms
                t = (args[1] if len(args) > 1 else kwargs.get("tensor"))[0]
            elif op == "reduce":
                t = args[0] if args else kwargs.get("tensor")
            else:
                return
            nbytes = t.numel() * DTYPE_BYTES.get(t.dtype, t.element_size())
            stat = self.stats.setdefault(op, _OpStat())
            stat.count += 1
            stat.bytes += nbytes
            key = (op, t.numel(), str(t.dtype))
            self.detail[key] = self.detail.get(key, 0) + 1
        except Exception:  # counting must never break training
            pass

    def total_bytes(self) -> int:
        return sum(s.bytes for s in self.stats.values())

    def as_dict(self) -> dict:
        """JSON-safe snapshot for tests and report files."""
        return {
            "rank": self.rank,
            "total_bytes": self.total_bytes(),
            "ops": {op: {"count": s.count, "bytes": s.bytes} for op, s in sorted(self.stats.items())},
            "detail": {f"{op}|numel={n}|{dt}": c for (op, n, dt), c in sorted(self.detail.items())},
        }

    def summary(self, title: str = "") -> str:
        lines = [f"[comms] {title} rank={self.rank} total={self.total_bytes() / 1e6:.2f} MB"]
        for op, s in sorted(self.stats.items()):
            lines.append(f"[comms]   {op:26s} x{s.count:<5d} {s.bytes / 1e6:10.2f} MB")
        return "\n".join(lines)


# -------------------------------------------------------------- spawn runner


def load_chapter(rel_path: str, mod_name: str):
    """Import a chapter module that lives in a digit-prefixed directory
    (``01_naive/naive_dp.py`` — not a legal package name).

    The module is registered under ``mod_name`` in ``sys.modules`` and its
    directory lands on ``sys.path``, so functions defined in it are
    picklable — the requirement for ``spawn_dp`` (spawn children re-import
    the module by name).
    """
    path = REPO_ROOT / rel_path
    spec = spec_from_file_location(mod_name, path)
    module = module_from_spec(spec)
    sys.modules[mod_name] = module
    str_dir = str(path.parent)
    if str_dir not in sys.path:
        sys.path.insert(0, str_dir)
    spec.loader.exec_module(module)
    return module


def spawn_dp(rel_path: str, mod_name: str, entry_name: str, world_size: int, port: int,
             entry_kwargs: dict | None = None, timeout_s: int = 1800):
    """Run ``<chapter>.entry_name(rank, world_size, *args)`` on ``world_size``
    local gloo ranks — one *subprocess* per rank (the torchrun mental model:
    independent interpreters rendezvousing over tcp, results passed as JSON).

    The chapter module is identified by *strings* (digit-prefixed directories
    are not importable package names), and each child re-imports it itself.
    The entry must return a JSON-serializable value (per-step metric dicts).

    torchrun is the primary launch path (see each chapter's README); this
    runner exists for the equivalence tests and as the no-torchrun fallback.
    """
    import json as _json
    import subprocess
    import tempfile
    import time

    args_json = _json.dumps(entry_kwargs or {})
    with tempfile.TemporaryDirectory(prefix="minimesh-dp-") as tmp:
        procs = []
        for rank in range(world_size):
            env = dict(os.environ)
            env.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
                       RANK=str(rank), WORLD_SIZE=str(world_size), LOCAL_RANK=str(rank))
            log_path = Path(tmp) / f"rank{rank}.log"
            json_path = Path(tmp) / f"rank{rank}.json"
            proc = subprocess.Popen(
                [sys.executable, "-m", "parallel.data_parallel.common",
                 "--child", "--rel-path", rel_path, "--mod-name", mod_name,
                 "--entry-name", entry_name, "--rank", str(rank),
                 "--json-out", str(json_path), "--args-json", args_json],
                cwd=str(REPO_ROOT), env=env,
                stdout=open(log_path, "w"), stderr=subprocess.STDOUT,
            )
            procs.append((rank, proc, json_path, log_path))

        deadline = time.monotonic() + timeout_s
        results: list = [None] * world_size
        errors: list[str] = []
        for rank, proc, json_path, log_path in procs:
            remaining = max(1.0, deadline - time.monotonic())
            try:
                rc = proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = -9
                errors.append(f"rank {rank}: TIMED OUT")
            if rc != 0 or not json_path.exists():
                errors.append(f"rank {rank}: exit={rc}\n--- log ---\n" + _tail(log_path))
                continue
            payload = _json.loads(json_path.read_text())
            if isinstance(payload, dict) and "__error__" in payload:
                errors.append(f"rank {rank}: {payload['__error__']}")
            else:
                results[rank] = payload
        if errors:
            raise RuntimeError("spawn_dp child failure(s):\n" + "\n".join(errors))
    return results


def _tail(path: Path, lines: int = 40) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return "(no log)"


def _child_entry(rel_path: str, mod_name: str, entry_name: str,
                 rank: int, world_size: int, entry_kwargs: dict, json_out: str) -> None:
    """In-child body of spawn_dp: env-init gloo, run the chapter entry,
    dump its (JSON-serializable) return value to ``json_out``."""
    dist.init_process_group("gloo", rank=rank, world_size=world_size,
                            init_method="env://")
    module = load_chapter(rel_path, mod_name)
    out = getattr(module, entry_name)(rank=rank, world_size=world_size, **entry_kwargs)
    dist.barrier()
    dist.destroy_process_group()
    Path(json_out).write_text(json.dumps(out))


class _ChildError:
    def __init__(self, rank: int, message: str):
        self.rank = rank
        self.message = message


# ----------------------------------------------------- subprocess child CLI --


def _main() -> None:
    """``python -m parallel.data_parallel.common --child ...`` — the spawn_dp
    child process body (kept here so children need only this importable file)."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--rel-path", required=True)
    parser.add_argument("--mod-name", required=True)
    parser.add_argument("--entry-name", required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--json-out", required=True)
    parser.add_argument("--args-json", default="[]")
    ns = parser.parse_args()
    world_size = int(os.environ["WORLD_SIZE"])
    try:
        _child_entry(ns.rel_path, ns.mod_name, ns.entry_name, ns.rank, world_size,
                     json.loads(ns.args_json), ns.json_out)
    except Exception:
        import traceback

        Path(ns.json_out).write_text(json.dumps({"__error__": traceback.format_exc()}))
        raise


if __name__ == "__main__" and "--child" in sys.argv:
    _main()


__all__ = [
    "CommsMeter",
    "MODEL_SIZES",
    "MiniMindConfig",
    "MiniMindForCausalLM",
    "REPO_ROOT",
    "BaselineConfig",
    "build_everything",
    "dp_build_model",
    "dp_init",
    "dp_logger",
    "load_chapter",
    "meter_summary",
    "metered_entry",
    "model_numel",
    "seed_rank",
    "spawn_dp",
]
