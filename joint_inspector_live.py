"""Refit the inspector and both review stages without loading prediction masks."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from boundary_affinity import examples, train
from joint_inspector import JointReview
from vacant_area_live import verify


def inspect(folder, seed, roots, indices):
    model = train(examples(roots, seed), seed)

    def factory(root, fit_seed):
        return JointReview.fit(roots, root, fit_seed, boundary=model)

    for index in indices:
        yield verify(folder, seed, roots, index, review_factory=factory)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument(
        "--indices", nargs="+", type=int, choices=range(5), default=list(range(5))
    )
    args = parser.parse_args()
    for result in inspect(args.folder, args.seed, args.roots, args.indices):
        print(json.dumps(result, allow_nan=False), flush=True)
