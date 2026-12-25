"""Hold out each product from neural training and compare single-role readouts."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from .role_choice import RoleChoice, strongest
from .set_completion import hide_one
from .soft_layout import evidence
from .soft_layout_check import run


def experiment(training, seed, held, memory, validation):
    raw = RoleChoice.fit(training, seed, bounded=False)
    bounded = RoleChoice.fit(training, seed)
    x, y = hide_one(validation)
    weight = bounded.calibrate(evidence(memory, x), y)

    def predict(x):
        data = evidence(memory, x)
        return {
            "held": held.predict(data),
            "strongest": strongest(held, data),
            "raw": raw.predict(data),
            "bounded": bounded.predict(data),
            "adjusted": bounded.adjusted(data, weight),
        }

    return predict, {"weight": weight}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(args.roots, args.seed, experiment=experiment),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
