"""Isolate region initialization by holding the neural patch features fixed."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .patch_origin import cluster, fit, inputs


def agreement(samples, held, seed, attempts):
    cv.setRNGSeed(seed)
    labels, centers = cluster(samples, 4, attempts)
    ids = labels.ravel()
    loss = float(np.square(samples - centers[ids]).sum(1).mean())
    codes = centers / np.linalg.norm(centers, axis=1, keepdims=True)
    predicted = (held @ codes.T).argmax(-1)
    scores = np.stack(
        [(predicted[:, ids == i] == i).mean(1) for i in range(len(codes))], 1
    )
    return {
        "loss": loss,
        "sizes": np.bincount(ids).tolist(),
        "agreement": float(scores.min(1).mean()),
    }


@torch.no_grad()
def run(root, seed, starts):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    x = np.stack([inputs(im) for im in train[::4]])
    with torch.enable_grad():
        net, a, b = fit(x, seed)

    def predict(v):
        return net(torch.from_numpy((v - a) / b)).softmax(-1).numpy()

    mu = np.mean([predict(v) for v in x[::3]], 0)
    samples = np.sqrt(mu.reshape(-1, 64))
    held = np.sqrt(np.stack([predict(inputs(im)).reshape(-1, 64) for im in val]))
    return {
        i: {n: agreement(samples, held, i, n) for n in (3, 12)}
        for i in dict.fromkeys([seed, *range(starts)])
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--starts", type=int, default=16)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(args.root, args.seed, args.starts),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
