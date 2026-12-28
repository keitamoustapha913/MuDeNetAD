"""Measure context prediction and simulate incompatible identities at the feature level."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .site_blend import Blend
from .site_displacement import Displacement, observe
from .site_field import Field
from .site_imprint import Imprint
from .site_inset import Inset
from .site_region_presence import Region


def compare(model, val):
    rows = [observe(model.blend, im) for im in val]
    colors = np.stack([r[0] for r in rows])
    labels = np.array([r[1] for r in rows])
    # Pair each validation context with every other observed identity.
    other = labels[:, None] != labels[None, :]
    print("compatible pairs", len(rows), "incompatible pairs", other.sum())
    for name, predicted in zip(model.names[1:], model.identities(colors), strict=True):
        accepted = predicted[:, None] == labels[None, :]
        print(
            name,
            "correct identities",
            np.trace(accepted),
            "accepted conflicts",
            (accepted & other).sum(),
        )


def check(root, seed):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    regions = Region.learn(train, val, seed)
    field = Field.learn(regions, train, val, seed)
    inner = Inset.learn(regions, train, val, seed)
    imprint = Imprint.learn(inner, train, val, seed)
    blend = Blend.learn(imprint, field, train, val, seed)
    model = Displacement.learn(blend, train, val, seed)
    print(root.name, seed, "eligible", model is not None)
    if model is not None:
        compare(model, val)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    for root in parser.parse_args().roots:
        for seed in (42, 7):
            check(root, seed)
