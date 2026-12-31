"""Limit spillover from visibly abnormal zones into predictions elsewhere."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from adjacent_inventory import AdjacentOccupancy
from occupancy_check import check
from occupancy_completion import discrepancy
from occupancy_control import examples
from quantity_control import evaluate
from stable_appearance import StableAppearance


class RobustOccupancy(AdjacentOccupancy):
    def expected(self, data):
        mean = np.broadcast_to(self.model.mean.numpy(), data.shape)
        errors = discrepancy(data, mean)
        context = np.where((errors > self.cutoffs["mean"])[..., None], mean, data)
        return {
            "mean": mean,
            "single": self.model.predict(context, 1),
            "block": self.model.predict(context, 2),
        }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if len(sys.argv) == 1:
        for seed in [42, 7]:
            model = RobustOccupancy(
                examples(300, 100), examples(90, 123), seed, encoder=StableAppearance
            )
            print(
                json.dumps(
                    [seed, "RobustOccupancy", evaluate(model, examples(90, 456))],
                    allow_nan=False,
                ),
                flush=True,
            )
    for root in map(Path, sys.argv[1:]):
        print(
            json.dumps(
                [root.name, check(root, StableAppearance, RobustOccupancy)],
                allow_nan=False,
            ),
            flush=True,
        )
