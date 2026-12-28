"""Measure transfer on controlled color loss with independently fitted trackers."""

import argparse
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .site_blend import Blend
from .site_color_transfer import RAW, learn
from .site_cross_patch import Cross
from .site_cross_section_check import challenge as strip_edits
from .site_field import Field
from .site_imprint import Imprint
from .site_inset import Inset
from .site_pallor_check import challenge as frame_edits
from .site_region_presence import Region
from .site_visible_link import VisibleLink


def discover(root, seed):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    region = Region.learn(train, val, seed)
    field = Field.learn(region, train, val, seed)
    inner = Inset.learn(region, train, val, seed)
    imprint = Imprint.learn(inner, train, val, seed)
    blend = Blend.learn(imprint, field, train, val, seed)
    visible = VisibleLink.learn(Cross.learn(train, val, seed), train, val, seed)
    return blend, visible


def challenges(frame, strip, images):
    if frame is not None:
        for i, profile in enumerate(frame.profiles):
            if profile is not None:
                yield "frame", i, frame_edits(frame, images, i)[1][:, -1]
    if strip is not None:
        for amount in (0.5, 0.75):
            yield "strip", amount, strip_edits(strip, images, amount)[1][:, -1]


def check(roots, seed):
    views = {(root, seed): discover(root, seed) for root in roots}
    for (root, _), models in learn(views, roots, seed).items():
        images = load_normals(root / "test/good")
        for mode in ("full", "residual", "positive", "selected", *RAW):
            for kind, setting, scores in challenges(*models[mode], images):
                print(
                    seed,
                    root.name,
                    mode,
                    kind,
                    setting,
                    len(scores),
                    (scores > 0).sum(),
                    100 * scores.mean() if len(scores) else None,
                    flush=True,
                )
        del images


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs=5)
    args = parser.parse_args()
    for seed in (42, 7):
        check(args.roots, seed)
