"""Replay learned pit outlines after the surface contrast check."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_link_memory import Review as Link
from .shared_material_outline import Review as Material
from .shared_palette_refine_report import compare, load_prior, unpack
from .shared_pose_recheck import Review as Anchor
from .shared_pose_recheck import options
from .shared_surface_contrast import Review as Contrast
from .shared_surface_pit import Review
from .shared_texture_consistency_report import add


def run(root, archive, seeds=(42, 7), review_type=Review):
    train = [read(p) for p in sorted(root.glob("train/good/*.png"))[:96]]
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    reviews = {}
    for s in seeds:
        contrast = Contrast.learn(train, valid, s)
        reviews[s] = (
            Anchor.learn(train, valid, s),
            Material.learn(train, valid, s),
            Link.learn(train, valid, s),
            contrast,
            review_type.learn(train, valid, s, contrast.parts) if contrast else None,
        )

    for seed, (_, _, _, _, review) in reviews.items():
        prefix = f"{root.name} {seed}"
        if review is None:
            yield f"{prefix} inactive"
        else:
            for role, model in review.models.items():
                yield f"{prefix} {role} axis {model.axis.round(4).tolist()} limits {model.limits.round(4).tolist()}"
    rows = {s: {} for s in seeds}
    fired = {s: [] for s in seeds}
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        key = path.relative_to(root).as_posix()
        shape = image.shape[:2]
        predictions = {}
        for seed, (anchor, material, link, contrast, review) in reviews.items():
            raw = unpack(archive[root.name, seed, key], shape)
            prior = options(anchor, image, raw)["recheck"]
            if material is not None:
                prior = material.options(image, prior)["joint"]
            if link is not None:
                candidate = link.candidate(image)
                if candidate is not None:
                    prior = candidate
            if contrast is not None:
                prior = contrast.options(image, prior)["joint"]
            predictions[seed] = {"prior": prior}
            if review is not None:
                opts = review.options(image, prior)
                predictions[seed].update(opts)
                if not np.array_equal(opts["joint"], predictions[seed]["prior"]):
                    fired[seed].append(key)
        label = path.parent.name
        truth = (
            np.zeros(shape, bool)
            if label == "good"
            else load_mask(root, label, path, shape)
        )
        for seed, opts in predictions.items():
            add(rows[seed], label, truth, opts)
    for seed in seeds:
        prefix = f"{root.name} {seed}"
        if reviews[seed][-1] is not None:
            yield (f"{prefix} changed {len(fired[seed])} " + " ".join(fired[seed]))
        yield from compare(prefix, rows[seed])
        for method, group in rows[seed].items():
            avg = np.mean(
                [
                    200 * h / (a + p)
                    for label, a, h, p in group
                    if label == "logical_anomalies"
                ]
            )
            yield f"{prefix} logical_mean {method} {avg:.3f}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    prior = load_prior("shared_palette_prior.txt.xz")
    for root in map(Path, sys.argv[1:]):
        for line in run(root, prior):
            print(line, flush=True)
