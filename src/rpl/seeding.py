"""Seed all the random number generators in one call."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_global_seeds(seed: int) -> None:
    """Seed Python, NumPy and PyTorch.

    This does not seed the environment. Do that with env.reset(seed=...).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
