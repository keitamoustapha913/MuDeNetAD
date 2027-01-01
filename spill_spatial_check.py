"""Reconstruct the original warnings and compare their spatial support to proposals."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_disagreement_live import ConflictReview
from joint_inspector import JointReview
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score, unpack
from spill_identity import proposal
from spill_identity_check import groups
from spill_object_report import starting
from spill_spatial import SpatialReview, measure
from surface_transfer_masks import decode


def inspect(roots):
    root = roots[1]
    expected = starting()[root.name]
    data = groups()
    keys = set().union(*(row[2][-2] for group in data for row in group))
    joint = JointReview.fit(roots, root, 42)
    conflict = ConflictReview(root, 42)
    nets = [n for n, _ in conflict.model.models]
    valid = load_normals(root / "validation/good")
    review = SpatialReview(nets, valid)
    result = {}
    with lzma.open(".artifacts/five/completion-42-1.xz", "rb") as f:
        name, seed, order = json.loads(f.readline())
        if name != root.name or seed != 42 or sorted(order) != sorted(expected):
            raise ValueError("Different source")
        for k in order:
            path = root / "test" / (k + ".png")
            image = read(path)
            shape = image.shape[:2]
            packed = f.read((int(np.prod(shape)) + 7) // 8)
            if len(packed) != (int(np.prod(shape)) + 7) // 8:
                raise ValueError("Truncated archive")
            if k not in keys:
                continue
            prior = joint.predict(image, unpack(packed, shape))
            if prior.any():
                prior = conflict.predict(image, prior)
            rows = []
            for group in data:
                masks = [
                    decode(r[2][-2][k], shape) if k in r[2][-2] else None for r in group
                ]
                item = proposal(masks)
                if item is None:
                    rows.append(None)
                    continue
                region, _, agreement = item
                evidence_rows = measure(nets, review.banks, image, prior, region)
                rows.append(
                    [
                        int(region.sum()),
                        agreement,
                        int((region & prior).sum()),
                        evidence_rows,
                    ]
                )
            if any(rows):
                truth = (
                    load_mask(root, path.parent.name, path, shape)
                    if path.parent.name != "good"
                    else np.zeros(shape, bool)
                )
                if score(prior, truth) != expected[k]:
                    raise ValueError(k)
                result[k] = [int(prior.sum()), rows]
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(inspect(list(map(Path, sys.argv[1:]))), allow_nan=False))
