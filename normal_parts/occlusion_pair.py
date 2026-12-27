"""Simulate local covers and broader removals in a normal texture field."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .quiet_patch import fit, propose, texture
from .quiet_results import ARCHIVE, strength


def describe(x, center, spread, inside):
    # Compare both sides of the putative outline at a scale set by its area.
    if not inside.any():
        raise ValueError("Empty proposal")
    radius = max(2, round(np.sqrt(inside.sum() / np.pi)))
    outer = cv.dilate(
        inside.astype("uint8"),
        cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2),
    ).astype(bool)
    ring = outer & ~inside
    if not ring.any():
        ring = inside
    result = []
    for mask in (inside, ring):
        obs = x[mask]
        ref = center[mask]
        delta = (ref - obs) / spread[mask]
        values = np.concatenate((obs, ref, delta, np.abs(delta)), axis=1)
        result.extend(values.mean(0))
        result.extend(values.std(0))
    return np.array(result, dtype="f")


def examples(fields, center, spread, rng, repeats):
    h, w = center.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    pairs = []
    for field in fields:
        # Component removal reveals a low-contrast surface elsewhere in this photo.
        smooth = np.argwhere(field[..., 0] <= np.quantile(field[..., 0], 0.2))
        for _ in range(repeats):
            y, x = rng.integers([h, w])
            radius = rng.uniform(0.06, 0.18) * min(h, w)
            dist = (yy - y) ** 2 + (xx - x) ** 2
            mask = dist <= radius**2
            wide = dist <= (radius * rng.uniform(1.25, 2.5)) ** 2
            base = np.expm1(field[mask])
            covered = field.copy()
            covered[mask] = np.log1p(
                base.mean(0)
                * rng.uniform([0.25, 0.45], [0.65, 0.95])
                * rng.uniform(0.8, 1.2, base.shape)
            )
            erased = field.copy()
            donor = field[tuple(smooth[rng.integers(len(smooth))])]
            erased[wide] = np.maximum(
                0, donor + rng.normal(0, [0.18, 0.06], (wide.sum(), 2))
            )
            pairs.append(
                [describe(v, center, spread, mask) for v in (field, erased, covered)]
            )
    return np.stack(pairs)


def generate(root, out):
    with lzma.open(ARCHIVE, "rt") as f:
        archive = json.load(f)
    fields = [texture(read(p)) for p in sorted(root.glob("train/good/*.png"))[::4]]
    val = [texture(read(p)) for p in sorted(root.glob("validation/good/*.png"))]
    for seed, records in archive.items():
        state = fit(fields, int(seed))
        center, spread, _ = state
        rng = np.random.default_rng(int(seed))
        train = examples(fields, center, spread, rng, 6)
        cal = examples(val, center, spread, rng, 3)
        validation, images = records[root.name]
        cutoff = max(strength(v, True) for v in validation)
        keys = []
        vectors = []
        for key, row in images.items():
            if strength(row[:4], True) <= cutoff:
                continue
            image = read(root / "test" / f"{key}.png")
            meta, outline = propose(image, state)
            if not np.allclose(meta, row[:4]) or outline.sum() != row[-1]:
                raise ValueError("Proposal mismatch")
            keys.append(key)
            vectors.append(describe(texture(image), center, spread, outline[::4, ::4]))
        np.savez_compressed(
            out / f"{root.name}_{seed}.npz",
            train=train,
            cal=cal,
            keys=keys,
            vectors=np.array(vectors, dtype="f").reshape(-1, train.shape[-1]),
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    generate(*map(Path, sys.argv[1:]))
