"""Probe the learned relationship with paired interventions on normal bottles."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from bottle_parts import BottleParts, liquid, read, register


def probe(root):
    cv.setNumThreads(1)
    model = BottleParts([read(f) for f in sorted((root / "train/good").glob("*.png"))])
    images = [
        register(read(f))[0] for f in sorted((root / "validation/good").glob("*.png"))
    ]
    if not images:
        raise ValueError("The swap probe needs the original normal validation split")
    groups = np.array(
        [np.linalg.norm(model.centers - liquid(im), axis=1).argmin() for im in images]
    )
    for other in (False, True):
        detected = 0
        for i, image in enumerate(images):
            donors = np.flatnonzero((groups != groups[i]) == other)
            donor = next(k for k in np.roll(donors, i) if k != i)
            sample = image.copy()
            sample[265:425, 96:224] = images[donor][265:425, 96:224]
            _, (events, *_) = model.predict(sample)
            detected += "mismatch" in events
        print(
            "Different liquid" if other else "Same liquid", detected, "of", len(images)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    probe(parser.parse_args().root)
