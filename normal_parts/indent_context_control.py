"""Measure the sensitivity cost of context calibration on synthetic dents."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import indent_context as context


def check(root):
    base = context.base
    for cell, params, nets, models, limit, _ in context.learn(root):
        images = base.load_normals(root / "validation/good")
        bank, _ = base.items.crops(images, cell, params)
        normal = base.field(nets, bank, params[0])
        previous = max(base.items.dep.injury.strongest(row)[0] for row in normal)
        rng = np.random.default_rng(42)
        changed, masks = zip(*(base.indent(tile, rng) for tile in bank), strict=True)
        fields, x, y = context.observations(nets, np.stack(changed), params[0])
        scores = context.residual(models, x, y)
        target = np.stack(masks).reshape(len(bank), 48, 2, 48, 2).mean((2, 4)) >= 0.5
        hits = []
        for field, truth in zip(fields.reshape(-1, 48, 48), target, strict=True):
            _, (_, v, u) = base.items.dep.injury.strongest(field[None])
            hits.append(truth[v, u])
        print(
            root.name,
            len(bank),
            int(np.sum(hits)),
            int(np.sum((y > previous) & hits)),
            int(np.sum((scores > limit) & hits)),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in parser.parse_args().roots:
        check(root)
