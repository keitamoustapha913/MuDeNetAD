import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .shared_origin import Origin, Review
from .warning_cache import score


def run(root, seed):
    train, valid = [load_normals(root / s / "good") for s in ("train", "validation")]
    model = Origin.learn(train, valid, seed)
    if model is None:
        return root.name, seed, None
    control = Origin(model.base, train, valid, seed, True)
    review = Review(model, train, valid, seed)
    if review.region is not None:
        print(
            seed,
            review.region,
            review.inventory.model.count,
            np.unique(review.limits, return_counts=True),
            file=sys.stderr,
        )
    rows = {}
    for path in sorted((root / "test").glob("*/*.png")):
        image = read(path)
        proposals = model.options(image)
        proposals.update({"mix_" + k: v for k, v in control.options(image).items()})
        proposals["base"] = model.base.predict(image)
        proposals.update(review.reviews(image, proposals))
        group = path.parent.name
        truth = (
            load_mask(root, group, path, image.shape[:2])
            if group != "good"
            else np.zeros(image.shape[:2], bool)
        )
        rows[group + "/" + path.stem] = [
            int(truth.sum()),
            {k: score(v, truth)[1:] for k, v in proposals.items() if v.any()},
        ]
    return root.name, seed, rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in sys.argv[2:]:
        print(
            json.dumps(run(Path(root), int(sys.argv[1])), separators=(",", ":")),
            flush=True,
        )
