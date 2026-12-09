"""torchrun hello-world: the minimal runnable torch.distributed example.

All three verification tiers share this code, switching only via ``--backend``:

- ``gloo`` (L1): CPU multi-process or in-container verification of parallel logic;
- ``nccl`` (L2): real GPU communication on a single multi-GPU node (needs NVIDIA GPUs).

What it verifies:

1. ``init_process_group``: rank / local_rank / world_size resolve correctly;
2. allreduce sum: all ranks reduce to ``0+1+...+(world_size-1)``;
3. allgather: every rank collects the full data set.

Run::

    # L1: local 4-process gloo
    torchrun --nproc-per-node=4 deploy/torchrun/hello_distributed.py --backend gloo

    # L2: single-node multi-GPU NCCL (with GPUs)
    torchrun --nproc-per-node=<#GPUs> deploy/torchrun/hello_distributed.py --backend nccl

    # In a container (image presets OMP_NUM_THREADS=1 etc.)
    torchrun --nproc-per-node=2 deploy/torchrun/hello_distributed.py --backend gloo
"""

from __future__ import annotations

import argparse
import os
import socket
import time

import torch
import torch.distributed as dist


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--backend",
        choices=("gloo", "nccl"),
        default="gloo",
        help="communication backend: gloo for L1 (CPU), nccl for L2 (GPU)",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()

    # Injected by torchrun; MASTER_ADDR/PORT are decided by the rendezvous.
    # For cross-pod in-cluster usage see deploy/torchrun/.
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    if args.backend == "nccl":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    # gloo (CPU) needs no device; nccl (GPU) must bind the current card first,
    # and pass device_id to init_process_group explicitly to avoid
    # device-initialization races
    device_id = None
    if args.backend == "nccl":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        device_id = device
    else:
        device = torch.device("cpu")

    dist.init_process_group(backend=args.backend, device_id=device_id)
    try:
        hostname = socket.gethostname()
        # Wait for all ranks before starting the timer so output order stays readable
        dist.barrier()
        start = time.monotonic()
        dist.barrier()
        init_done_ms = (time.monotonic() - start) * 1000

        # --- check 1: allreduce sum -------------------------------------
        # Each rank contributes its own rank value; the sum must equal 0+1+...+(N-1)
        tensor = torch.tensor([rank], dtype=torch.int64, device=device)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        expected = world_size * (world_size - 1) // 2
        assert tensor.item() == expected, (
            f"rank{rank}: allreduce sum {tensor.item()} != expected {expected}"
        )

        # --- check 2: allgather ------------------------------------------
        gathered = [torch.zeros(1, dtype=torch.int64, device=device) for _ in range(world_size)]
        dist.all_gather(gathered, torch.tensor([rank], dtype=torch.int64, device=device))
        assert [t.item() for t in gathered] == list(range(world_size))

        print(
            f"[hello] rank={rank} local_rank={local_rank} world_size={world_size} "
            f"backend={args.backend} device={device.type} host={hostname} "
            f"allreduce_sum={tensor.item()} (expected {expected}) "
            f"allgather_ok=True init_barrier={init_done_ms:.1f}ms",
            flush=True,
        )

        # Rank 0 prints the summary — the "job succeeded" marker in pod logs
        if rank == 0:
            print(
                f"[hello] rank0: {world_size} ranks allreduce/allgather verified "
                f"on backend={args.backend} — OK",
                flush=True,
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
