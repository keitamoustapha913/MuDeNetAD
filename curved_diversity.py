"""Vary the number of synthetic versions per crop under a fixed training budget."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from curved_factor import inspect
from normal_parts.site_curved import fit


def verify_draws(n, copies, seed):
    if n < 1 or copies < 1:
        raise ValueError("Invalid training bank")

    # Capture the state after the real initializer, before drawing any minibatch.
    states = []
    randint = torch.randint

    def capture(*args, **kwargs):
        states.append(torch.get_rng_state())
        return randint(*args, **kwargs)

    with patch.object(torch, "randint", capture):
        fit([np.zeros((96, 96, 3), np.uint8)], seed, steps=1)
    (state,) = states

    def draw(size):
        generator = torch.Generator().set_state(state)
        return torch.stack(
            [randint(size, (16,), generator=generator) for _ in range(400)]
        )

    original = draw(n)
    expanded = draw(n * copies)
    if not torch.equal(original, expanded % n):
        raise ValueError("Changed crop selection")
    return len(expanded.unique())


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for result in inspect(Path(sys.argv[1]), int(sys.argv[2]), copies=4):
        print(json.dumps(result, allow_nan=False), flush=True)
