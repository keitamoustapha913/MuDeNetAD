"""Measure how much of a healthy reference is needed to estimate translation."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from shared_registration import Matcher, learn, offsets, unit
from shared_registration_check import data, metrics


class Support:
    def __init__(self, profiles, radius=32):
        self.center = Matcher.from_profiles(profiles, radius)
        self.radius = radius
        self.mean = [np.mean(axis, axis=0) for axis in zip(*profiles, strict=True)]

    @classmethod
    def from_profiles(cls, profiles, radius=32):
        return cls(profiles, radius)

    def inputs(self, profiles):
        full = []
        reverse = []
        r = self.radius
        for avg, query in zip(self.mean, profiles, strict=True):
            m = len(avg)
            idx = np.arange(r, m - r)[None] + np.arange(-r, r + 1)[:, None]
            reverse.append((unit(query[idx]) * unit(avg[r:-r])[None]).sum(1))
            idx = np.arange(m)[None] + np.arange(-r, r + 1)[:, None] + r
            target = np.pad(unit(query), ((r, r), (0, 0)))
            full.append((target[idx] * unit(avg)[None]).sum(1))
        return np.concatenate(
            [self.center.inputs(profiles), np.stack(reverse), np.stack(full)], axis=-1
        )


def run(roots):
    groups = []
    for root in roots:
        groups.append(data(root, Support))
        print("Prepared", root.name, file=sys.stderr, flush=True)
    for i, root in enumerate(roots):
        _, _, test, shifts = groups[i]
        tx, ty = [
            np.concatenate([g[j] for k, g in enumerate(groups) if k != i])
            for j in (0, 1)
        ]
        results = {}
        for name, sl in [
            ("center", slice(0, 10)),
            ("reverse", slice(10, 20)),
            ("full", slice(20, 30)),
            ("joint", slice(None)),
        ]:
            x = test[..., sl]
            results[name] = {
                "equal": metrics(x.mean(-1).argmax(-1) - x.shape[-2] // 2, shifts)
            }
            for seed in [42, 7]:
                model = learn(tx[..., sl], ty, seed)
                results[name][str(seed)] = metrics(offsets(model, x), shifts)
        print(root.name, json.dumps(results), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    run(list(map(Path, sys.argv[1:])))
