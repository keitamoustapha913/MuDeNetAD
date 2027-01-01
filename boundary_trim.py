"""Compare selective boundary removal to erosion and geometry alone."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from boundary_affinity import examples, proposals, train
from boundary_affinity_check import summarize
from completion_check import inspect_archive


def geometry(x):
    out = x.copy()
    for i in (1, 11, 21):
        out[:, i + 1 : i + 10] = 0
    return out


class ShapeOnly(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(torch.from_numpy(geometry(x.numpy())))


def review(visual, shape, image, mask):
    eroded = (
        cv.erode(mask.astype("B"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3)))
        > 0
    )
    results = {"erode": eroded if eroded.any() else mask}
    for key, net in (("shape", shape), ("trim", visual)):
        results[key] = proposals(net, image, mask)["trim"]
    if any((out & ~mask).any() for out in results.values()):
        raise ValueError("Added pixels in trim control")
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument("--archives", nargs="+", required=True, type=Path)
    args = parser.parse_args()
    x, y = examples(args.roots, args.seed)
    visual = train((x, y), args.seed)
    shape = ShapeOnly(train((geometry(x), y), args.seed))
    for path in args.archives:
        data = inspect_archive(
            path, args.roots, lambda im, m, _: review(visual, shape, im, m)
        )
        lines = Path(f"paired_fresh_{data[1]}.txt").read_text().splitlines()
        result = summarize(data, lines, methods=("prior", "erode", "shape", "trim"))
        print(json.dumps([args.seed, *result], allow_nan=False), flush=True)
