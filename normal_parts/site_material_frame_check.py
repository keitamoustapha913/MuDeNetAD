"""Measure frame stability and separate changes in sampling sites from their order."""

import argparse
from pathlib import Path

import numpy as np

from . import site_material_codes as codes
from . import site_material_mixture as mixture
from .data import load_normals


def stability(train, val):
    contrasts = np.stack([mixture.contrasts(im[None]) for im in train])
    idx = np.random.default_rng(42).integers(len(train), size=(1000, len(train)))
    samples = contrasts[idx].sum(1)
    frame = mixture.orientation(train)
    unique = (samples == samples.max(1, keepdims=True)).sum(1) == 1
    same = unique & (samples.argmax(1) == frame) if frame is not None else ~unique
    return frame, mixture.orientation(val), int(same.sum())


def regions(data, seed, undo):
    model = codes.fit(data, seed)
    average = codes.encode(model, data).mean(0)
    return [mask for mask, _ in codes.interiors(np.rot90(average, undo))]


def sampling(train, seed):
    original = np.stack([codes.patches(im) for im in train[::6]])
    turned = np.stack(
        [codes.patches(np.ascontiguousarray(np.rot90(im, -1))) for im in train[::6]]
    )
    base = regions(original, seed, 0)
    print("Reference areas", [int(m.sum()) for m in base])
    for name, data, undo in [
        ("Order", np.rot90(original, -1, axes=(1, 2)).copy(), 1),
        ("Grid", np.rot90(turned, axes=(1, 2)).copy(), 0),
        ("Both", turned, 1),
    ]:
        candidates = regions(data, seed, undo)
        print(
            name,
            "best IoU for each reference region",
            [
                round(
                    float(
                        max(
                            ((m & q).sum() / (m | q).sum() for q in candidates),
                            default=0,
                        )
                    ),
                    4,
                )
                for m in base
            ],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--sampling-seed", type=int)
    args = parser.parse_args()
    for root in args.roots:
        train = load_normals(root / "train/good")
        val = load_normals(root / "validation/good")
        print(
            root.name,
            "training, validation, agreeing resamples",
            stability(train, val),
            flush=True,
        )
        if args.sampling_seed is not None:
            sampling(train, args.sampling_seed)
