"""Compare distant votes, neural aggregation and an independent-site control."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_texture_consistency_report import add, summary
from .shared_witness import Witness, decide, heat, sample


def run(root):
    train, valid, test = [
        sorted(root.glob(p + "/*.png"))
        for p in ("train/good", "validation/good", "test/*")
    ]

    def batch(paths):
        return torch.stack([sample(read(p)) for p in paths])

    t = batch(train)
    v = batch(valid)
    shapes = []
    features = []
    for path in test:
        image = read(path)
        shapes.append(image.shape[:2])
        features.append(sample(image))
    q = torch.stack(features)
    masks = {}
    for seed in (42, 7):
        model = Witness(t, seed)
        errors = model.errors(v)
        maps = {k: [] for k in errors}
        for part in q.split(32):
            for k, e in model.errors(part).items():
                maps[k].append(heat(e))
        for k, e in errors.items():
            name = f"net{seed} {k}"
            print(
                root.name,
                name,
                "healthy_mse",
                round(e.square().mean().item(), 5),
                flush=True,
            )
            masks[name] = decide(heat(e), torch.cat(maps[k])).numpy().astype("uint8")
    rows = {}
    for i, p in enumerate(test):
        shape = shapes[i]
        label = p.parent.name
        truth = (
            load_mask(root, label, p, shape)
            if label != "good"
            else np.zeros(shape, bool)
        )
        add(
            rows,
            label,
            truth,
            {
                k: cv.resize(m[i], shape[::-1], interpolation=cv.INTER_NEAREST).astype(
                    bool
                )
                for k, m in masks.items()
            },
        )
    print(*summary(root.name, rows), sep="\n", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in sys.argv[1:]:
        run(Path(root))
