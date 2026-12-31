"""Withhold each product from neural training and calibrate using its natural extremes."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from peak_discriminator import fit, prepare, tensor, training_rows
from peak_discriminator_check import check
from tile_reliability_check import empty


@torch.no_grad()
def limits(clean, nets, strength):
    if strength.shape != (len(clean),):
        raise ValueError("Missing position responses")
    values = {"position": strength}
    for seed, net in nets.items():
        prob = torch.cat([net(x).flatten().sigmoid() for x in tensor(clean).split(256)])
        values[str(seed)] = strength * prob.numpy()
    values["both"] = np.minimum(values["42"], values["7"])
    return {k: float(v.max()) for k, v in values.items()}


def source(examples, target):
    if target not in examples or len(examples) < 2:
        raise ValueError("Missing source or target")
    return np.concatenate([v for k, v in examples.items() if k != target], axis=1)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    stats = {}
    examples = {}
    strengths = {}
    for root in sorted(map(Path, sys.argv[1:])):
        bank, mean, scale = prepare(root)
        stats[root] = (mean, scale)
        strengths[root] = []
        examples[root] = np.concatenate(
            list(
                training_rows(
                    bank, np.random.default_rng(42), strengths=strengths[root]
                )
            ),
            axis=1,
        )
        del bank
    images = empty()
    for root, (mean, scale) in stats.items():
        data = source(examples, root)
        nets = {s: fit(data, s) for s in (42, 7)}
        del data
        extra = limits(examples[root][0], nets, np.concatenate(strengths[root]))
        print(
            json.dumps(check(root, mean, scale, nets, images, extra), allow_nan=False),
            flush=True,
        )
