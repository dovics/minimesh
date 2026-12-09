"""tests package: numerical-equivalence harness and unit tests.

Currently provides the shared randomness entry point ``set_seed``
used by all training scripts; the model chapter will build the full
harness (fixed seed → same init/data → loss/gradient comparisons).
"""

from .utils import set_seed

__all__ = ["set_seed"]
