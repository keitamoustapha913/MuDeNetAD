"""Rebuild the surface fallback from normal photos and check every empty baseline prediction."""

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .extent_mass_results import read as archive
from .five_product_audit import COUNTS
from .rare_confirm import response
from .rare_confirm_results import apply, before, records
from .rare_local import background, calibrate, segment
from .rare_patch import fit, maps, outline, peaks, samples
from .rare_patch_check import prepare


@dataclass
class Fallback:
    table: np.ndarray
    model: torch.nn.Module
    margin: float
    average: float
    neural: float
    offset: np.ndarray
    limits: np.ndarray

    def predict(self, image):
        shape = image.shape[:2]
        if response(image, self.table) > self.margin:
            fixed, learned = maps([self.model], self.table, image)
            if (
                outline(fixed, self.average, shape).any()
                and outline(learned, self.neural, shape).any()
            ):
                return segment(learned, self.offset, self.limits, shape, multi=True)
        return np.zeros(shape, bool)


def calibrations(root, models, table):
    train = sorted(root.glob("train/good/*.png"))
    val = sorted(root.glob("validation/good/*.png"))
    normal = [response(read(p), table) for i, p in enumerate(train) if i % 3]
    normal.extend(response(read(p), table) for p in val)
    margin = max(normal) + np.std(normal)

    def collect(paths):
        return list(zip(*(maps(models, table, read(p)) for p in paths), strict=True))

    offsets = collect(train[2::6])
    values = collect(val)
    for i, model in enumerate(models, 1):
        offset = background(offsets[i])
        yield Fallback(
            table,
            model,
            margin,
            max(0, max(map(peaks, values[0]))),
            max(0, max(map(peaks, values[i]))),
            offset,
            calibrate(values[i], offset),
        )


def verify(roots):
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Supply all five products")
    banks, refs = zip(*(prepare(root) for root in roots), strict=True)
    data = samples(banks, refs)
    seeds = ("42", "7")
    models = [fit(data, int(s)) for s in seeds]
    prior = {s: before(s) for s in seeds}
    saved = records()
    evidence = archive("rare_confirm")
    expected = {s: apply(prior[s], saved, evidence, s) for s in seeds}
    for root, table in zip(roots, refs, strict=True):
        name = root.name
        for s, fallback in zip(seeds, calibrations(root, models, table), strict=True):
            checked = changed = 0
            for key, base in prior[s][name].items():
                if base[2]:
                    continue
                path = root / "test" / (key + ".png")
                mask = fallback.predict(read(path))
                truth = (
                    load_mask(root, path.parent.name, path, mask.shape)
                    if path.parent.name != "good"
                    else np.zeros_like(mask)
                )
                actual = [int(truth.sum()), int((mask & truth).sum()), int(mask.sum())]
                if actual != list(expected[s][name][key]):
                    raise ValueError((s, name, key, actual))
                checked += 1
                changed += int(mask.any())
            print(name, s, checked, changed, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    verify(list(map(Path, sys.argv[1:])))
