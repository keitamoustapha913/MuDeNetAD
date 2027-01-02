"""Test the same scorer on each excluded product using healthy calibration."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_group_reference import Memory, features, simulate, train
from .shared_pigment_report import recount
from .shared_predictive_groups import GROUPS, SIDE, Normal, describe, fit, regions
from .shared_texture_consistency_report import add


def prepare(x, seed):
    w = fit(x, seed)
    edited, mask = simulate(x, w, seed + 100)
    a = torch.arange(SIDE) // 4
    r, c = torch.cartesian_prod(a, a).T
    grid = torch.nn.functional.one_hot(r * 6 + c, GROUPS).float()
    return {
        name: Memory.learn(x, m, edited, mask)
        for name, m in [("learned", w), ("grid", grid)]
    }


def predict(banks, i, query, seed):
    for name in ("learned", "grid"):
        scores = banks[i][name][0].compare(query)
        samples = [b[name][1] for j, b in enumerate(banks) if j != i]
        if name == "learned":
            yield "patch", scores[..., 1]
            yield "joint", scores[..., 4]
            local = train([(s[..., :2], t) for s, t in samples], seed)
            yield (
                "local_net",
                local(features(scores[..., :2])).squeeze(-1).clamp(max=20).exp(),
            )
        model = train(samples, seed)
        yield name + "_net", model(features(scores)).squeeze(-1).clamp(max=20).exp()


def evaluate(banks, i, y, z, seed):
    for name, ratios in predict(banks, i, torch.cat([y, z]), seed):
        baseline = torch.ones(SIDE * SIDE)
        masses = np.stack([regions(s, baseline) for s in ratios])
        yield name, masses[len(y) :], masses[: len(y)].max()


def batch(paths):
    return torch.stack([describe(read(p)) for p in paths])


def run(seed, roots):
    normals = []
    banks = []
    for root in roots:
        x = batch(sorted(root.glob("train/good/*.png"))[:96])
        norm = Normal.learn(x)
        normals.append(norm)
        banks.append(prepare(norm.apply(x), seed))
    for i, root in enumerate(roots):
        paths = sorted(root.glob("test/*/*.png"))
        y = normals[i].apply(batch(sorted(root.glob("validation/good/*.png"))))
        z = normals[i].apply(batch(paths))
        masks = {
            k: (s > limit).astype("B") for k, s, limit in evaluate(banks, i, y, z, seed)
        }
        rows = {}
        for j, path in enumerate(paths):
            shape = read(path).shape[:2]
            label = path.parent.name
            truth = (
                np.zeros(shape, bool)
                if label == "good"
                else load_mask(root, label, path, shape)
            )
            add(
                rows,
                label,
                truth,
                {
                    k: cv.resize(
                        v[j].reshape(SIDE, SIDE),
                        shape[::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                    for k, v in masks.items()
                },
            )
        for name in masks:
            yield f"{seed} {root.name} {name} {recount(rows[name])}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(int(sys.argv[1]), list(map(Path, sys.argv[2:]))):
        print(line, flush=True)
