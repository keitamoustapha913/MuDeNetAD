"""Replay a fixed-layout detector's last check without its neural encoder."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .conditional_texture import ConditionalTexture, observations
from .data import load_normals, read
from .spatial import LocalRange, patches


class RawRange(LocalRange):
    def features(self, image):
        return patches(image)


class PositionTexture(ConditionalTexture):
    """Estimate the same three distributions at each position without color."""

    def __init__(self, images):
        super().__init__()
        mean = 0.0
        total = 0.0
        for n, image in enumerate(images[::3], 1):
            _, detail = observations(image)
            delta = detail - mean
            mean = mean + delta / n
            total += delta * (detail - mean)
        self.mean = mean
        self.scale = np.maximum(np.sqrt(total / n), 0.15)
        self.fit_background(images[::5])

    def excess(self, image):
        _, detail = observations(image)
        return ((detail - self.mean) / self.scale).mean(-1)


def replay(root, report, *, texture=False):
    """Compare only images that reached the last check in a full run."""
    if report["model"] != "Materials" or report["split"] != "all":
        raise ValueError("Expected a complete material-layout evaluation")
    images = load_normals(root / "train/good")
    model = PositionTexture(images) if texture else RawRange(None, images)
    eligible = [[], ["unexpected_texture"], ["unexpected_gap_color"]]
    if not texture:
        eligible.append(["unusual_patch"])
    model.calibrate(load_normals(root / "validation/good"))
    rows = {}
    for key, row in report["per_image"].items():
        if row["events"] not in eligible:
            continue
        path = Path(key + ".png")
        pred = model.predict(read(root / "test" / path)) > 0
        if not pred.any():
            continue
        group = path.parent.name
        truth = (
            np.zeros_like(pred)
            if group == "good"
            else load_mask(root, group, path, pred.shape)
        )
        hits = int((pred & truth).sum())
        rows[key] = [
            int(pred.sum()),
            hits,
            float(2 * hits / (pred.sum() + truth.sum())),
        ]
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--texture", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    print(
        json.dumps(
            replay(
                args.root, json.loads(args.report.read_text()), texture=args.texture
            ),
            indent=2,
        )
    )
