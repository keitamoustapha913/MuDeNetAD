"""Measure substitution checks on all images and previously silent cases."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .landmark_inventory import LandmarkInventory
from .mixture import Balance, Mixture, coherence, colors
from .spatial import SpatialNet, separate
from .variable_regions import regions


def discover(train, validation, seed):
    landmarks = learn_landmarks(train, seed, refine=True)
    inventory = LandmarkInventory.learn(landmarks, validation, fixed=True)
    parts = regions(train, inventory, seed)
    model = SpatialNet.learn(train, seed)
    field = model.appearance_field(train, parts[0][::4, ::4].shape)
    for part in parts:
        group = separate(part[::4, ::4], field)
        if len(group) > 1:
            yield from group


def controls(train, validation, images, mask, seed):
    model = Mixture.learn(train, validation, mask, seed)
    x = torch.tensor(np.concatenate([colors(im)[mask] for im in train]))
    centers, _ = kmeans2(
        ((x - model.mean) / model.scale).numpy()[::13],
        4,
        minit="++",
        seed=seed,
        iter=20,
    )

    @torch.no_grad()
    def row(im):
        z = (torch.from_numpy(colors(im)[mask]) - model.mean) / model.scale
        p = model.net(z).softmax(-1).numpy()
        hard = np.eye(4, dtype="f")[cdist(z.numpy(), centers).argmin(1)]
        return np.stack([coherence(mask, p), p.mean(0), coherence(mask, hard)])

    normal = np.stack([row(im) for group in (train, validation) for im in group])
    test = np.stack([row(im) for im in images])
    result = {}
    for j, key in enumerate(("paired", "amount", "nearest")):
        balance = Balance.calibrate(normal[:, j])
        result[key] = np.array([balance.substitution(v) for v in test[:, j]])
        if j == 0:
            np.testing.assert_array_equal(balance.floor, model.balance.floor)
            result["deficit"] = (test[:, j] < balance.floor).any(1)
    return result


def compare(root, base, train, validation, masks, seed):
    keys = list(base["counts"])
    images = [read(root / "test" / (key + ".png")) for key in keys]
    results = [controls(train, validation, images, m, seed) for m in masks]
    report = {}
    for method in results[0]:
        alerts = [
            k
            for k, hit in zip(
                keys, np.logical_or.reduce([r[method] for r in results]), strict=True
            )
            if hit
        ]
        report[method] = {
            "alerts": alerts,
            "silent": [k for k in alerts if base["counts"][k][1] == 0],
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    data = json.loads(args.baseline.read_text())["runs"][args.root.name]
    train = load_normals(args.root / "train/good")
    validation = load_normals(args.root / "validation/good")
    print(
        json.dumps(
            {
                s: compare(
                    args.root,
                    r,
                    train,
                    validation,
                    discover(train, validation, int(s)),
                    int(s),
                )
                for s, r in data.items()
            }
        )
    )
