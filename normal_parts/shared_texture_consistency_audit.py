"""Measure how much annotated damage survives each texture filter, after training."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .data import read
from .shared_texture_consistency import support, surface


def stages(sample, inside, limit):
    texture, peak, mean, _ = sample
    intensity = inside & (peak < limit) & (mean > 35)
    active = intensity & (texture > 3)
    closed = cv.morphologyEx(active.astype("B"), cv.MORPH_CLOSE, np.ones((3, 3), "B"))
    return inside, intensity, active, closed > 0


def audit(root):
    train = sorted(root.glob("train/good/*.png"))[:96]
    samples = np.stack([surface(read(p)) for p in train])
    inside = support(samples) > 0
    peak = np.percentile(samples[:, 3], 97)
    rows = []
    for path in sorted(root.glob("test/structural_anomalies/*.png")):
        image = read(path)
        shape = image.shape[:2]
        truth = load_mask(root, path.parent.name, path, shape)
        counts = [int(truth.sum())]
        for stage in stages(surface(image), inside, peak):
            mask = (
                cv.resize(
                    stage.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST
                )
                > 0
            )
            counts.append(int((mask & truth).sum()))
        rows.append(counts)
        yield f"{root.name} {path.stem} " + " ".join(map(str, counts))
    for label, totals in [
        ("pixels", np.sum(rows, axis=0)),
        ("photos", (np.array(rows) > 0).sum(axis=0)),
    ]:
        yield f"{root.name} {label} " + " ".join(map(str, totals))


if __name__ == "__main__":
    cv.setNumThreads(1)
    mode, *paths = sys.argv[1:]
    roots = list(map(Path, paths))
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    lines = [line for root in roots for line in audit(root)]
    text = "\n".join(lines) + "\n"
    file = Path("shared_texture_consistency_audit.txt")
    if mode == "write":
        file.write_text(text)
    elif mode != "verify" or text != file.read_text():
        raise ValueError("Audit mismatch")
