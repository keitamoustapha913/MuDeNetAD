"""Draw region assignments from healthy photos only. Colors are local to each fit."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from .data import read
from .shared_zone import descriptors, group_sites


def panel(root):
    bank = np.stack(
        [descriptors(read(p)) for p in sorted((root / "train/good").glob("*.png"))]
    )
    labels = group_sites(bank, 8, 42)
    # Order colors by average brightness for visual comparison alone.
    light = np.array([bank[..., 0][:, labels == j].mean() for j in range(8)])
    colors = light.argsort().argsort()
    tile = cv.applyColorMap((colors[labels] * 32 + 12).astype("B"), cv.COLORMAP_VIRIDIS)
    tile = cv.resize(tile, None, fx=2, fy=2, interpolation=cv.INTER_NEAREST)
    canvas = np.full((220, 224, 3), 255, "B")
    h, w = tile.shape[:2]
    canvas[(220 - h) // 2 : (220 - h) // 2 + h, (224 - w) // 2 : (224 - w) // 2 + w] = (
        tile
    )
    return canvas


if __name__ == "__main__":
    cv.setNumThreads(1)
    result = np.hstack([panel(Path(p)) for p in sys.argv[1:]])
    if not cv.imwrite(
        "shared_zone_regions.png", result, [cv.IMWRITE_PNG_COMPRESSION, 9]
    ):
        raise OSError("Unable to write region diagram")
