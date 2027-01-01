"""Measure all pixelwise vote combinations on previously confirmed photos."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_density import project
from context_disagreement_live import ConflictReview
from context_weave import Weave, crop, residual
from context_weave_transfer_report import proposals, source
from joint_inspector import JointReview
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score, unpack


def histogram(masks, truth):
    votes = sum(m.astype("uint8") << i for i, m in enumerate(masks))
    return [
        np.bincount(votes.ravel(), minlength=8).tolist(),
        np.bincount(votes[truth], minlength=8).tolist(),
    ]


def redraw(model, im):
    e = residual(model.models, im, model.width)
    return project(crop(e.mean(-1), model.floors[0], "full"), im.shape[:2])


def check(roots, index, review=None):
    root = roots[index]
    expected = source()[root.name]
    (_, a), (_, b) = proposals()[root.name]
    wanted = a.keys() & b.keys()
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    fits = [Weave.learn(train, valid, 5, pair) for pair in ((42, 7), (13, 29))]
    del train, valid
    joint = JointReview.fit(roots, root, 42)
    conflict = ConflictReview(root, 42)
    rows = {}
    with lzma.open(f".artifacts/five/completion-42-{index}.xz", "rb") as f:
        name, seed, keys = json.loads(f.readline())
        if name != root.name or seed != 42 or sorted(keys) != sorted(expected):
            raise ValueError("Wrong archive")
        for key in keys:
            path = root / "test" / (key + ".png")
            im = read(path)
            shape = im.shape[:2]
            packed = f.read((shape[0] * shape[1] + 7) // 8)
            if key not in wanted:
                continue
            prior = unpack(packed, shape)
            if not prior.any():
                raise ValueError("Requires separate empty-mask surface review")
            base = conflict.predict(im, joint.predict(im, prior))
            masks = [base, *[redraw(m, im) for m in fits]]
            truth = (
                load_mask(root, path.parent.name, path, shape)
                if path.parent.name != "good"
                else np.zeros(shape, bool)
            )
            for i, (mask, ref) in enumerate(zip(masks, [expected, a, b], strict=True)):
                if score(mask, truth) != ref[key]:
                    raise ValueError((key, i, score(mask, truth), ref[key]))
            rows[key] = (
                histogram(masks, truth) if review is None else review(im, masks, truth)
            )
        if f.read(1) or rows.keys() != wanted:
            raise ValueError("Incomplete candidates")
    return root.name, rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            check(list(map(Path, sys.argv[2:])), int(sys.argv[1])),
            separators=(",", ":"),
        )
    )
