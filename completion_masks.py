"""Pack only predictions verified against a complete paired inspection."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from paired_live import identity
from vacant_area_live import verify


class Capture:
    def __init__(self):
        self.rows = []

    def predict(self, image, prior):
        self.rows.append(np.packbits(prior).tobytes())
        return prior


def export(folder, seed, roots, index, path):
    capture = Capture()
    tag, products = identity(roots, seed)
    product, _, n, changes = verify(
        folder, seed, roots, index, review_factory=lambda *_: capture
    )
    keys = products[index]["keys"]
    if (
        changes
        or n != len(capture.rows)
        or len(keys) != n
        or tag != (folder / "identity").read_bytes()
    ):
        raise ValueError("Incomplete capture")
    header = json.dumps([product, seed, keys]).encode() + b"\n"
    blob = lzma.compress(header + b"".join(capture.rows), preset=3)
    if len(blob) > 180000:
        raise ValueError("Archive exceeds space allowance")
    with path.open("xb") as f:
        f.write(blob)
    print(product, seed, n, len(blob))


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    folder, seed, index, path, *roots = sys.argv[1:]
    export(
        Path(folder),
        int(seed),
        [Path(p).resolve() for p in roots],
        int(index),
        Path(path),
    )
