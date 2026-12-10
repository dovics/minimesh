"""Conftest: run pytest from the repo root (imports model/, tests/)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
