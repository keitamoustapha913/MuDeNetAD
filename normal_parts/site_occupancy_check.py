"""Regenerate occupancy proposals before scoring."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_excess import material
from .site_occupancy import Occupancy, inputs


@torch.no_grad()
def healthy_errors(model, train, val):
    """Mean squared probability error on healthy validation images, before thresholding."""

    def rows(ims):
        for im in ims:
            p = np.column_stack(model.detector.locate(im))
            a = material(im, p, model.mask, model.level, model.limit)
            if a is None:
                continue
            sel = model.mask[::5, ::5]
            x = inputs(p, a.shape, model.r)[sel]
            radius = np.rint(np.linalg.norm(x[:, :2], axis=1) * model.r).astype(int)
            yield x, radius, a[::5, ::5][sel]

    size = sum(model.mask.shape) + 1
    count = np.zeros(size)
    hits = np.zeros(size)
    total = 0
    spatial = 0
    for _, rad, y in rows(train):
        hits += np.bincount(rad, weights=y, minlength=size)
        count += np.bincount(rad, minlength=size)
        spatial = spatial + y.astype(float)
        total += 1
    radial = hits / count.clip(1)
    errors = []
    for x, rad, y in rows(val):
        learned = model.net(torch.from_numpy(x)).flatten().sigmoid().numpy()
        errors.append(
            [
                np.mean((pred - y) ** 2)
                for pred in (spatial / total, radial[rad], learned)
            ]
        )
    return len(errors), np.mean(errors, axis=0)


def collect(roots):
    data = {}
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        data[root.name] = {}
        for seed in (42, 7):
            print(root.name, seed, flush=True)
            model = Occupancy.learn(train, val, seed)
            record = None
            if model is not None:
                print("healthy errors", healthy_errors(model, train, val), flush=True)
                record = {tag: {} for tag in model.cuts}
                for path in sorted(root.glob("test/*/*.png")):
                    for label, mask in model.options(read(path)).items():
                        record[label].update(recount([path], root, [mask]))
                print(model.cuts, model.maxima, record, flush=True)
            data[root.name][str(seed)] = record
        del train, val
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if collect(map(Path, sys.argv[1:])) != archive("site_occupancy"):
        raise ValueError("Different excess predictions")
