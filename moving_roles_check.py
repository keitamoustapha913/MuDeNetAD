import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from moving_inspector import MovingInspector, prepare
from moving_roles import Roles, samples
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def check(root):
    train, valid = [load_normals(root / s / "good") for s in ("train", "validation")]
    base = prepare(train, valid)
    if base is None:
        return [root.name, len(train), None]
    space = base[0]
    dataset = samples(space, base[4], train)
    inspectors = {str(s): MovingInspector(base, s) for s in (42, 7)}
    models = (
        {}
        if dataset is None
        else {
            f"{s}_{int(c)}": Roles(dataset, s, c)
            for s in (42, 7, 13, 29)
            for c in (False, True)
        }
    )
    for image in valid:
        parts = space.extract(image)[1]
        for m in models.values():
            m.limit = max(m.limit, m.measure(image, parts)[0])
    rows = {}
    for path in sorted((root / "test").glob("*/*.png")):
        image = read(path)
        parts = space.extract(image)[1]
        prior = {k: m.predict(image) for k, m in inspectors.items()}
        options = {k: m.measure(image, parts) for k, m in models.items()}
        truth = (
            np.zeros(image.shape[:2], bool)
            if path.parent.name == "good"
            else load_mask(root, path.parent.name, path, image.shape[:2])
        )
        rows[path.parent.name + "/" + path.stem] = [
            int(truth.sum()),
            {k: score(v, truth)[1:] for k, v in prior.items() if v.any()},
            {
                k: [value, *score(mask, truth)[1:]]
                for k, (value, mask) in options.items()
                if mask.any()
            },
        ]
    return [
        root.name,
        len(train),
        [
            base[4],
            len(dataset[1]) if dataset else 0,
            {
                k: [m.expected.tolist(), m.matches, m.enabled, m.limit]
                for k, m in models.items()
            },
            rows,
        ],
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            check(Path(sys.argv[1])),
            default=lambda x: x.item(),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
