"""Compare detection of synthetic detail loss on healthy validation photos."""

import json
import lzma
import sys

import cv2 as cv
import numpy as np
import torch
from scipy.stats import rankdata

from .data import read
from .finish_context import condition
from .finish_context_check import experiments
from .finish_texture import fields


@torch.no_grad()
def probe(features, table, models):
    fake = features.copy()
    fake[:, 3:] += np.log(0.55)
    data = np.concatenate((features, fake))
    z = condition(data, table)
    n = len(features)
    scores = [-z[:, 3:].mean(1)]
    for i, m in enumerate(models):
        scores.append(m(torch.from_numpy(data if i < 2 else z)).flatten().numpy())
    if table.shape[-1] == 5:
        # Gaussian baseline. Compare the joint likelihood under the normal
        # model and a fixed reduction chosen at the training range midpoint.
        a, b, r, x, y = z.T
        va, vb, c = a * a + 0.01, b * b + 0.01, a * b * r
        shift = np.log((0.3 + 0.85) / 2)
        scores.append(
            shift
            * ((vb - c) * (x - shift / 2) + (va - c) * (y - shift / 2))
            / (va * vb - c * c)
        )
    return [float((rankdata(s)[n:].mean() - (n + 1) / 2) / n) for s in scores]


if __name__ == "__main__":
    spread = sys.argv[1:2] == ["--spread"]
    paths = sys.argv[2:] if spread else sys.argv[1:]
    prefix = "normal_parts_finish_spread" if spread else "normal_parts_finish_context"
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    data = {}
    for root, models, table in experiments(paths, spread):
        val = np.concatenate(
            [
                fields(read(p))[::6, ::6].reshape(-1, 5)
                for p in sorted(root.glob("validation/good/*.png"))
            ]
        )
        data[root.name] = probe(val, table, models)
        print(root.name, data[root.name], flush=True)
    with lzma.open(prefix + "_probe.xz", "wt") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
