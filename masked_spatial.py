"""Preserve local normal frequencies inside regions with shared neural expectations."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch
from torch.nn import functional as F

from masked_inventory import GRID, SIDE, TYPES, inventory, logits_for_all, unpack
from masked_inventory_check import check
from masked_partition import learned

NAMES = ("context", "position", "position_context")


class Spatial:
    def __init__(self, training):
        counts = F.one_hot(training, TYPES).sum(0)
        self.position = ((counts + 1) / (len(training) + TYPES)).log()

    def __call__(self, model, labels, *, inverse=None):
        cond = logits_for_all(model, inventory(labels))
        residual = cond - model.base
        # The same regional likelihood ratio updates every position in that group.
        local = self.position.expand(len(labels), -1, -1, -1)
        updated = (local + residual[:, :, None, :]).log_softmax(-1)

        def select(logp):
            return -logp.gather(3, labels[..., None]).squeeze(-1)

        values = torch.stack(
            (-cond.gather(2, labels), select(local), select(updated)), 1
        )
        if inverse is not None:
            values = values.flatten(2)[:, :, inverse].reshape_as(values)
        grid = unpack(values).reshape(len(labels), 3, GRID * SIDE, GRID * SIDE)
        return F.avg_pool2d(grid, 3, 1, 1, count_include_pad=False).numpy()


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode = sys.argv[1]
    partition = {"learned": learned, "squares": None}[mode]
    for root in map(Path, sys.argv[3:]):
        result = check(
            root,
            int(sys.argv[2]),
            names=NAMES,
            partition=partition,
            fit_measure=Spatial,
        )
        print(json.dumps([mode, result], allow_nan=False), flush=True)
