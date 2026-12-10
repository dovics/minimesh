"""Chapter 2 — data parallelism: naive DP → DDP → in-house ZeRO-1 → FSDP2."""

from .common import CommsMeter, dp_build_model, dp_init, dp_logger, seed_rank

__all__ = ["CommsMeter", "dp_build_model", "dp_init", "dp_logger", "seed_rank"]
