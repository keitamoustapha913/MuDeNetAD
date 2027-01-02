"""Form spatial groups from the appearance and movement of healthy patches."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .shared_dense_attention import fields
from .shared_dense_prior import evaluate


def features(train, mode):
    n, h, w, _ = train.shape
    yy, xx = np.mgrid[:h, :w].astype("f")
    coords = np.stack((yy / h, xx / w), axis=-1)
    if mode == "geometry":
        return coords
    if mode == "appearance":
        return np.dstack((coords, train.mean(0), train.std(0)))
    if mode == "variation":
        # Compare deviations in the same photos. Flat regions have little evidence.
        x = (train - train.mean(0)).transpose(1, 2, 0, 3).reshape(h, w, -1)
        return np.dstack((coords, x / np.sqrt(n).astype("f")))
    raise ValueError(mode)


def partition(train, mode, seed, count=16):
    x = features(train, mode)
    cv.setRNGSeed(seed)
    _, ids, _ = cv.kmeans(
        x.reshape(-1, x.shape[-1]),
        count,
        None,
        (cv.TERM_CRITERIA_MAX_ITER, 40, 0.0),
        3,
        cv.KMEANS_PP_CENTERS,
    )
    return ids.reshape(x.shape[:2])


def indices(labels):
    return [
        tuple(torch.from_numpy(a) for a in np.where(labels == i))
        for i in np.unique(labels)
    ]


def compare(train, images, nvalid, seed):
    scores, errors = {}, {}
    for mode in ("geometry", "appearance", "variation"):
        labels = partition(train, mode, seed)
        result, rmse = fields(train, images, nvalid, seed, areas=indices(labels))
        scores[mode] = result["learned"]
        errors[mode] = rmse["learned"]
    return scores, errors


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        for line in evaluate(root, compare):
            print(line, flush=True)
