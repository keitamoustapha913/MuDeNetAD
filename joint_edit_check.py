"""Verify joint masks and measure added and removed pixels separately."""

import base64
import json
import lzma
import sys
import zlib
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_disagreement_live import ConflictReview
from curved_consensus_audit import records
from joint_edit import fit_transfers, variants
from joint_inspector import JointReview
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score, unpack
from spill_object_report import starting


def check(roots, i):
    root = roots[i]
    base = records(42)[root.name]
    final = starting()[root.name]
    joint = JointReview.fit(roots, root, 42)
    conflict = ConflictReview(root, 42)
    valid = load_normals(root / "validation/good")
    models = fit_transfers(roots, root, valid, conflict)
    changes = {}
    with lzma.open(f".artifacts/five/completion-42-{i}.xz", "rb") as f:
        name, seed, order = json.loads(f.readline())
        if name != root.name or seed != 42 or sorted(order) != sorted(base):
            raise ValueError("Archive mismatch")
        for k in order:
            path = root / "test" / (k + ".png")
            image = read(path)
            shape = image.shape[:2]
            prior = unpack(f.read((int(np.prod(shape)) + 7) // 8), shape)
            mask = joint.predict(image, prior.copy())
            if mask.any():
                mask = conflict.predict(image, mask)
            edits = variants(models, image, mask)
            truth = (
                load_mask(root, path.parent.name, path, shape)
                if path.parent.name != "good"
                else np.zeros(shape, bool)
            )
            if (
                score(prior, truth) != base[k]
                or mask.any() != prior.any()
                or (mask.any() and score(mask, truth) != final[k])
            ):
                raise ValueError("Original warning changed")
            diff = {}
            for method, new in edits.items():
                if np.array_equal(mask, new):
                    continue
                add = new & ~mask
                remove = mask & ~new
                diff[method] = [
                    int(add.sum()),
                    int((add & truth).sum()),
                    int(remove.sum()),
                    int((remove & truth).sum()),
                ]
            if diff:
                changes[k] = diff
        if f.read(1):
            raise ValueError("Extra records")
    return [root.name, len(order), changes]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    data = check(list(map(Path, sys.argv[2:])), int(sys.argv[1]))
    print(
        base64.b64encode(
            zlib.compress(json.dumps(data, separators=(",", ":")).encode(), 9)
        ).decode()
    )
