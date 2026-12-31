"""Check whether forecast quantiles transfer to a held-out direction."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from normal_parts.data import load_normals
from travel_forecast import clearances, episodes, fit, gaps
from travel_support import discover, samples


def summarize(y, pred):
    residual = y[:, None] - pred
    q = np.array([0.5, 0.95])
    return {
        "loss": np.maximum(q * residual, (q - 1) * residual).mean(0).tolist(),
        "coverage": (residual <= 0).mean(0).tolist(),
        "crossings": int((pred[:, 0] > pred[:, 1]).sum()),
    }


@torch.no_grad()
def check(values, seed):
    result = []
    for i, side in enumerate(values):
        source = np.delete(values, i, axis=0)
        model, scale = fit(source, seed)
        _, target = episodes(source, np.random.default_rng(seed), 4096)
        nearest, y = episodes(side[None], np.random.default_rng(2027), 1024)
        x = torch.from_numpy(gaps(nearest))
        predicted = (model(torch.log1p(x / scale)) * scale).numpy()
        constant = np.broadcast_to(np.quantile(target, [0.5, 0.95]), predicted.shape)
        result.append(
            {"network": summarize(y, predicted), "constant": summarize(y, constant)}
        )
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    rows = discover(load_normals(Path(sys.argv[1]) / "train/good"))
    pos, _ = samples(rows, 42)
    print(json.dumps({s: check(clearances(pos), s) for s in (42, 7)}, allow_nan=False))
