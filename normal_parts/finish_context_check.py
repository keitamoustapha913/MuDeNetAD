"""Shared and leave-one-product-out networks for detecting lost surface texture."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .finish_area import expand, regions
from .finish_context import condition, moments, profile
from .finish_texture import fields, fit
from .five_product_audit import COUNTS


def bank(root):
    return np.concatenate(
        [
            fields(read(p))[::2, ::2].reshape(-1, 5)
            for p in sorted(root.glob("train/good/*.png"))[::4]
        ]
    )


@torch.no_grad()
def responses(image, models, table):
    f = fields(image)
    z = condition(f, table)
    return [-z[..., 3:].mean(2)] + [
        m(torch.from_numpy(f if i < 2 else z))[..., 0].numpy()
        for i, m in enumerate(models)
    ]


def peak(field):
    return float(cv.blur(field, (13, 13)).max())


def outline(field, limit, held, shape):
    if peak(field) <= held:
        return np.zeros(shape, bool)
    _, _, support = regions(field, [limit])
    if support is None or support.sum() < 169:
        return np.zeros(shape, bool)
    return expand(support, shape, 2)


def evaluate(root, models, table):
    val = sorted(root.glob("validation/good/*.png"))
    held = [p for i, p in enumerate(sorted(root.glob("train/good/*.png"))) if i % 4]

    def maxima(paths):
        return np.max(
            [[peak(f) for f in responses(read(p), models, table)] for p in paths],
            axis=0,
        )

    limits = maxima(val)
    cut = maxima(held)
    print(root.name, limits, cut, flush=True)
    records = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        shape = im.shape[:2]
        masks = [
            outline(f, t, h, shape)
            for f, t, h in zip(responses(im, models, table), limits, cut, strict=True)
        ]
        truth = (
            load_mask(root, p.parent.name, p, shape)
            if p.parent.name != "good"
            else np.zeros(shape, bool)
        )
        records[p.parent.name + "/" + p.stem] = [
            int(truth.sum()),
            [[int((m & truth).sum()), int(m.sum())] for m in masks],
        ]
    return {"validation": limits.tolist(), "held": cut.tolist(), "test": records}


def pair(x):
    return [fit(x, s) for s in (42, 7)]


def experiments(paths, spread=False):
    roots = sorted(map(Path, paths), key=lambda r: r.name)
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Supply all five products")
    banks = [bank(r) for r in roots]
    tables = [moments(b) if spread else profile(b) for b in banks]
    context = [condition(b, t) for b, t in zip(banks, tables, strict=True)]
    shared = pair(np.concatenate(banks)) + pair(np.concatenate(context))
    for i, root in enumerate(roots):
        transfer = pair(np.concatenate(context[:i] + context[i + 1 :]))
        yield root, shared + transfer, tables[i]


if __name__ == "__main__":
    spread = sys.argv[1:2] == ["--spread"]
    paths = sys.argv[2:] if spread else sys.argv[1:]
    prefix = "normal_parts_finish_spread" if spread else "normal_parts_finish_context"
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    data = {
        r.name: evaluate(r, models, t) for r, models, t in experiments(paths, spread)
    }
    with lzma.open(prefix + ".xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
