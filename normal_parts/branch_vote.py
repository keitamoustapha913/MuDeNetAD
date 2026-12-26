"""Preserve orientation-confirmed texture evidence across independent fits."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .agreement_inspector import vote
from .confirmed_dim import ConfirmedDim, DimInspector
from .data import load_normals, read
from .dim_conflict import resolve
from .spatial_tip import find_stage
from .warning_cache import pack, paths


def combine(masks, proposals, required=None):
    base = vote(masks)
    if required is None:
        matches = sum(
            2 * np.count_nonzero(m & base) > np.count_nonzero(m | base) for m in masks
        )
        required = 2 if 2 * matches > len(masks) else 1
    if len(proposals) != len(masks) or not 1 <= required <= len(masks):
        raise ValueError("Invalid specialist quorum")
    return resolve(base, sum(m.astype("int16") for m in proposals) >= required)


class BranchInspector:
    def __init__(self, prior):
        self.prior = prior
        self.route = prior.route

    @classmethod
    def learn(cls, train, val, seed):
        from .agreement_inspector import AgreementInspector

        return cls(AgreementInspector.learn(train, val, seed))

    def predict(self, image):
        if self.route != "mobile":
            return self.prior.predict(image)
        outputs = [model.predict(image) for model in self.prior.models]
        proposals = []
        for model in self.prior.models:
            stage = find_stage(model, DimInspector)
            if stage is None or stage.dim is None:
                return vote(outputs)
            proposals.append(stage.dim.predict(image))
        return combine(outputs, proposals)


def run(root, folder, seeds):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    for seed in seeds:
        model = ConfirmedDim.learn(train, val, seed)
        result = {}
        for path in paths(root):
            mask = model.predict(read(path))
            if mask.any():
                result[path.parent.name + "/" + path.stem] = pack(mask).hex()
        with lzma.open(folder / f"dim_{seed}.json.xz", "xt") as f:
            json.dump(result, f)
        print(seed, len(result), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(Path(sys.argv[1]), Path(sys.argv[2]), map(int, sys.argv[3:]))
