"""Compare learned and geometric outlines using the same extension alarms."""

import sys
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_ribbon import practice, predict
from .site_sweep import Sweep, outline, prepare


def control(model, prepared):
    _, (normal, _), held = prepared
    cutoff = np.percentile(np.median(normal[:, 23:26, 11:34], (1, 2)), 60)
    bank = np.array(held, dtype="f")
    ends = bank[np.median(bank[:, 23:26, 11:34], (1, 2)) > cutoff]
    if not len(ends):
        return None
    z, y = practice(ends, model.ref, 159, 500, smooth=True)
    patches = np.zeros((len(z), 48, 48), "f")
    patches[:, 16:32, 8:40] = z
    old = np.stack([outline(p, model.ref) for p in patches])[:, 16:32, 8:40]

    def dice(m):
        return float(
            (200 * (m * y).sum((1, 2)) / (m.sum((1, 2)) + y.sum((1, 2)))).mean()
        )

    return [dice(old), dice(predict(model.head, z) > 0.5)]


def collect(roots):
    prior = archive("site_sweep")
    data = {}
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        prepared = prepare(train, val)
        print(root.name, prepared is not None, flush=True)
        data[root.name] = {}
        for seed in (42, 7, 17, 23):
            rows = None
            original = prior[root.name][str(seed)]
            if (prepared is None) != (original is None):
                raise ValueError("Different route")
            if prepared is not None:
                model = Sweep.learn(prepared, seed)
                baseline = replace(model, head=None)
                rows = {"learned": {}, "control": control(model, prepared)}
                old = {}
                for path in sorted(root.glob("test/*/*.png")):
                    im = read(path)
                    mask = baseline.predict(im)
                    if mask.any():
                        old.update(recount([path], root, [mask]))
                        rows["learned"].update(
                            recount([path], root, [model.predict(im)])
                        )
                if old != original["learned"]:
                    raise ValueError("Different baseline predictions")
                print(seed, rows["control"], len(old), flush=True)
            data[root.name][str(seed)] = rows
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if collect(map(Path, sys.argv[1:])) != archive("site_ribbon"):
        raise ValueError("Different extension outlines")
