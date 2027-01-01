"""Pack predictions only after matching the full channel comparison."""

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np

from .shared_field_channels_report import evaluate

NAMES = ("mean", "peak", "spatial", "unplaced")


def write(root, folder):
    rows = []

    def capture(seed, path, shape, masks):
        packed = np.packbits(np.stack([masks[k] for k in NAMES]), axis=-1)
        rows.append((seed, str(path.relative_to(root)), shape, packed))

    lines = evaluate(root, capture)
    archive = Path("shared_field_channels_results.txt").read_text().splitlines()
    if lines != [s for s in archive if s.startswith(root.name + " ")]:
        raise ValueError(f"{root.name} prediction report changed")
    seeds, paths, shapes, masks = zip(*rows, strict=True)
    np.savez_compressed(
        folder / f"{root.name}.npz",
        seeds=seeds,
        paths=paths,
        shapes=shapes,
        masks=masks,
    )
    return root.name


if __name__ == "__main__":
    folder, *roots = map(Path, sys.argv[1:])
    folder.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for name in pool.map(write, roots, repeat(folder)):
            print(name, flush=True)
