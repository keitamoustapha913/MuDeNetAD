"""Probe inventory discovery on synthetic freely oriented components."""

import json

import cv2 as cv
import numpy as np
import torch

from . import pose_shortfall as ps
from .length_continuity import prepare_sample


def render(seed, lengths):
    if len(lengths) > 4:
        raise ValueError("At most four synthetic components")
    rng = np.random.default_rng(seed)
    im = np.full((420, 420, 3), 34, "B")
    for slot, length in zip(rng.permutation(4)[: len(lengths)], lengths, strict=True):
        angle = rng.uniform(-np.pi, np.pi)
        v = np.array([np.cos(angle), np.sin(angle)])
        center = np.array(
            [105 + 210 * (slot % 2), 105 + 210 * (slot // 2)]
        ) + rng.integers(-9, 10, 2)
        for off, w, h, col in [(0, length, 16, 185), (-(length - 18) / 2, 18, 24, 235)]:
            corners = cv.boxPoints(
                (tuple(map(float, center + v * off)), (w, h), float(np.rad2deg(angle)))
            )
            cv.fillConvexPoly(im, np.rint(corners).astype("i"), (col,) * 3)
    return im


def probe(lengths):
    train = [render(i, lengths) for i in range(32)]
    valid = [render(100 + i, lengths) for i in range(10)]
    data = prepare_sample(train, paired=False)
    trained = ps.learn_prepared(data, valid)
    if trained is None:
        raise ValueError("Could not learn synthetic inventory")
    observe, reference, _, _ = trained
    report = {
        "inventory": observe.inventory,
        "limits": [reference[s][0] for s in ps.SEEDS],
    }
    for missing in [None, *sorted(set(lengths))]:
        parts = list(lengths)
        if missing is not None:
            parts.remove(missing)
        classes = sorted(set(lengths))
        expected = sorted(classes.index(n) for n in parts)
        exact = identities = alarms = 0
        for i in range(20):
            image = render(200 + i, parts)
            row = observe(image)
            exact += int(all(len(row[s]) == len(parts) for s in ps.SEEDS))
            identities += int(
                all(sorted(item[0] for item in row[s]) == expected for s in ps.SEEDS)
            )
            blank = np.zeros(image.shape[:2], bool)
            alarms += int(ps.infer(row, reference, image, blank, 42).any())
        report["complete" if missing is None else f"missing_{missing}"] = {
            "exact": exact,
            "correct_inventory": identities,
            "alarms": alarms,
        }
    return report


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for lengths in [(102, 102), (100, 100, 130, 159)]:
        print(json.dumps(probe(lengths)), flush=True)
