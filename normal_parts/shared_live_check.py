"""Train and predict directly from photographs, without prior counts or masks."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import BIN, load_mask

from .data import load_normals, read
from .shared_live import Inspector
from .warning_cache import score


def run(root, seed):
    inspector = Inspector.learn(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        seed,
        review_material=False,
    )
    print(root.name, seed, inspector.route, file=sys.stderr, flush=True)
    records = {}
    for path in sorted((root / "test").glob("*/*.png")):
        image = read(path)
        mask = inspector.predict(image)
        control = None
        if inspector.route == "motion":
            field, _ = inspector.model.detector.predict(
                image, link_check=lambda _, flags: np.zeros_like(flags)
            )
            control = np.rint(field * 255) >= BIN
        group = path.parent.name
        truth = (
            load_mask(root, group, path, image.shape[:2])
            if group != "good"
            else np.zeros(image.shape[:2], bool)
        )
        row = score(mask, truth)
        if control is not None and not np.array_equal(mask, control):
            row.extend(score(control, truth)[1:])
        records[group + "/" + path.stem] = row
    return root.name, seed, inspector.route, records


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in sys.argv[2:]:
        print(
            json.dumps(run(Path(root), int(sys.argv[1])), separators=(",", ":")),
            flush=True,
        )
