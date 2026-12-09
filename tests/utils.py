"""Test & numerical-equivalence tooling. The harness (loss/gradient/parameter
snapshot comparisons) will be expanded here."""

from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed the python / numpy / torch random sources.

    All training and test scripts seed through this function so that:
    - the same seed → the same initialization and data order
      (the precondition for equivalence comparisons);
    - bare ``torch.manual_seed`` scattered in business code is banned
      (see AGENTS.md).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
