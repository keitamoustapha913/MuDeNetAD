"""Train with length-preserving turns of a thin extension from a normal component."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .axial_detail import AxialDetail, X, Y, fit, support
from .data import load_normals
from .end_profile import anchors
from .fine_surface_check import evaluate_detector


def pivot(view, end, rng, bend):
    start = rng.uniform(12, end - (end - 12) * 0.28)
    angle = rng.choice([-1, 1]) * rng.uniform(12, 86)
    center = 24 + rng.normal(0, 0.5)
    mat = cv.getRotationMatrix2D((start, center), angle, 1)
    delta = abs(Y - center)
    length = (X >= start) & (X <= end + 1)
    erase = np.clip(4.5 - delta, 0, 1) * length
    target = np.clip(2.4 - delta, 0, 1) * length
    background = np.median(view[np.r_[15:19, 30:34]], axis=0)
    detail = (view - background[None]).astype("f") * erase[..., None]
    result = view.astype("f") - detail
    if bend:
        size = view.shape[1::-1]
        result += cv.warpAffine(detail, mat, size)
        target = np.maximum(target, cv.warpAffine(target, mat, size))
    return np.uint8(result.clip(0, 255)), target.astype("f")


class Pivot(AxialDetail):
    @classmethod
    def learn(cls, train, val, seed):
        anchor = anchors(train)
        if anchor is None:
            return None
        views = np.concatenate([anchor.views(im)[0] for im in train])
        if not len(views):
            return None
        trace = support(views)
        if trace is None or not len(trace[1]):
            return None
        end, ids = trace
        net = fit(views, end, ids, seed, damage=pivot)
        model = cls(anchor, net, end, {}, True)
        scores = [model.best(im)[0] for im in val]
        model.limits = {str(q): float(np.quantile(scores, q)) for q in (0.9, 0.98, 1.0)}
        return model


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    model = Pivot.learn(
        *(
            load_normals(args.root / group / "good")
            for group in ("train", "validation")
        ),
        args.seed,
    )
    if model is None:
        raise ValueError("No recurring extension")
    record = evaluate_detector(args.root, model)
    with lzma.open(args.out / f"{args.seed}.json.xz", "xt") as stream:
        json.dump(record, stream, allow_nan=False)
