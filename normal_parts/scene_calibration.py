"""Re-estimate internal normalization on intact photographs after crop training."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .break_agreement import restore
from .data import load_normals
from .fine_surface_check import evaluate_detector
from .local_break import reduce
from .patch_balance_results import read


@torch.no_grad()
def calibrate(net, images, batch=4):
    layers = [
        layer for layer in net.modules() if isinstance(layer, torch.nn.BatchNorm2d)
    ]
    momentum = [layer.momentum for layer in layers]
    if len(images) < batch:
        raise ValueError("Too few calibration scenes")
    for layer in layers:
        layer.reset_running_stats()
        layer.momentum = None
    net.train()
    try:
        # Use equal batch sizes for the cumulative mean.
        for start in range(0, len(images) - batch + 1, batch):
            x = torch.from_numpy(
                np.stack([reduce(im) for im in images[start : start + batch]])
            )
            net(x)
    finally:
        net.eval()
        for layer, value in zip(layers, momentum, strict=True):
            layer.momentum = value


def evaluate(root, folder, mode, seed):
    baseline = read(Path(f"normal_parts_local_break_{mode}.json.xz"))[seed]
    model = restore(folder, seed, baseline)
    train, val = (
        load_normals(root / group / "good") for group in ("train", "validation")
    )
    calibrate(model.net, train)
    for name, images in (("train", train), ("val", val)):
        model.limits[name] = np.max(
            [model.score(im)[1] for im in images], axis=0
        ).tolist()
    return evaluate_detector(root, model)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = sys.argv[1]
    result = evaluate(Path(sys.argv[2]), Path(sys.argv[4]), sys.argv[5], seed)
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "xt") as stream:
        json.dump(result, stream, allow_nan=False)
