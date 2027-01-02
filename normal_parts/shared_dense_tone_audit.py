"""Audit color changes at healthy peaks and test controlled brightness shifts."""

import sys
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_dense_attention import describe
from .shared_dense_identity import grid, palette
from .shared_dense_light import offsets
from .shared_dense_regions import indices
from .shared_dense_slots import fit, load_collections, partition
from .shared_dense_tones import changes, kernel, render, width


def audit(labels, train, valid, healthy, seed):
    areas = indices(labels)
    n = len(valid)
    photos = np.concatenate(
        [
            valid,
            healthy,
            np.clip(valid - 2 / 127.5, -1, 1),
            np.clip(valid + 2 / 127.5, -1, 1),
        ]
    )
    for name in ("hard", "half", "gray_half"):
        x = np.concatenate([train, photos])
        if name == "gray_half":
            x = np.clip(x - offsets(train, x).mean(-1, keepdims=True), -1, 1)
        centers = palette(x[: len(train)], seed)
        mix = kernel(centers, 0 if name == "hard" else width(centers) / 2)
        bank, hist = describe(x[: len(train)], centers, areas=areas)
        observed, query = describe(x[len(train) :], centers, areas=areas)
        delta, scale = changes(hist @ mix, query @ mix)
        z = delta / scale.sqrt()
        maps = np.stack(render(bank, observed, areas, mix, z))
        peaks = maps.max((1, 2))
        fired = peaks > peaks[:n].max()
        seen = np.flatnonzero(fired[n : -2 * n]) + n
        yield f"{name} healthy {len(seen)}/{len(healthy)} darker {sum(fired[-2 * n : -n])}/{n} brighter {sum(fired[-n:])}/{n}"
        if name == "hard":
            counts = Counter()
            for photo in seen:
                site = np.unravel_index(maps[photo].argmax(), labels.shape)
                slot = labels[site]
                row = z[slot, photo]
                code = int(row.abs().argmax())
                counts[code, "excess" if row[code] > 0 else "shortage"] += 1
            for (code, kind), count in counts.most_common(3):
                bgr = ((centers[code] + 1) * 127.5).round().int().tolist()
                yield f"peak_group {kind} bgr {bgr} count {count}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    collections = load_collections(roots)
    models = {seed: fit(collections, seed) for seed in (42, 7)}
    for root, train in zip(roots, collections, strict=True):
        valid, good = [
            np.stack([grid(read(p)) for p in sorted(root.glob(pattern))])
            for pattern in ("validation/good/*.png", "test/good/*.png")
        ]
        for seed, model in models.items():
            for line in audit(partition(model, train), train, valid, good, seed):
                print(root.name, seed, line, flush=True)
