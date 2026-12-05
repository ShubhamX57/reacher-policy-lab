import random

import numpy as np
import torch

from rpl.seeding import set_global_seeds


def draw():
    return random.random(), np.random.rand(), torch.rand(1).item()


def test_set_global_seeds_is_reproducible():
    set_global_seeds(7)
    a = draw()
    set_global_seeds(7)
    b = draw()
    set_global_seeds(8)
    c = draw()
    assert a == b
    assert a != c
