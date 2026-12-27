"""Deterministic seeding utilities."""
from __future__ import annotations

import hashlib
import random
from typing import Any


def set_seed(seed: int) -> None:
    """Seed random, numpy, and torch (if installed)."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def derive_seed(*parts: Any) -> int:
    """Derive a deterministic 31-bit integer seed from arbitrary parts via SHA-1."""
    joined = "|".join(str(p) for p in parts)
    digest = hashlib.sha1(joined.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) & 0x7FFFFFFF
