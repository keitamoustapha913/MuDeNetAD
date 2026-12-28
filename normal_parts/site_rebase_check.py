"""Check both placement and area calibration on native and moved views."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .extent_mass_results import read as archive
from .five_product_audit import metrics
from .site_beacon import locate
from .site_pose_check import transform
from .site_rebase import Layout, groups, observation, render, shared


def views(root):
    rng = np.random.default_rng(16)
    for path in sorted(root.glob("test/*/*.png")):
        g = path.parent.name
        im = read(path)
        truth = (
            load_mask(root, g, path, im.shape[:2])
            if g != "good"
            else np.zeros(im.shape[:2], bool)
        )
        key = g + "/" + path.stem
        yield "native", key, im, truth
        if g != "structural_anomalies":
            moved, mat = transform(im, rng)
            yield (
                "moved",
                key,
                moved,
                cv.warpAffine(
                    truth.astype("B"), mat, im.shape[1::-1], flags=cv.INTER_NEAREST
                )
                > 0,
            )


def collect(roots):
    roots = list(roots)
    data = {root.name: None for root in roots}

    def collections():
        for root in roots:
            print(root.name, flush=True)
            yield (
                root,
                load_normals(root / "train/good"),
                load_normals(root / "validation/good"),
            )

    selected = list(groups(collections()))
    for seed in (42, 7):
        net = shared(selected, seed)
        for root, train, pop, sites, _, mode in selected:
            if mode != "stationary":
                continue
            if data[root.name] is None:
                data[root.name] = {}
            samples = list(views(root))
            # Match single-photo inference even when CPU convolution batching varies.
            points = [locate(net, [s[2]], pop)[0] for s in samples]
            result = {"native": {}, "moved": {}}
            for recenter in (False, True):
                model = Layout.learn(train, pop, sites, net, seed, recenter=recenter)
                label = "new" if recenter else "old"
                for (view, key, im, truth), p in zip(samples, points, strict=True):
                    occ, active, ratio = observation(model.pose, model.model, im, p)
                    for tag, expected in [
                        ("raw", 1.0),
                        ("mean", model.expected.mean()),
                        ("site", model.expected),
                    ]:
                        mask = render(occ, active, ratio, expected)
                        result[view].setdefault(label + "_" + tag, {})[key] = [
                            int(truth.sum()),
                            int((truth & mask).sum()),
                            int(mask.sum()),
                        ]
                for view, variants in result.items():
                    for k, rows in variants.items():
                        if k.startswith(label):
                            print(
                                seed,
                                view,
                                k,
                                metrics(
                                    [
                                        (p.split("/")[0], v)
                                        for p, v in rows.items()
                                        if not p.startswith("structural")
                                    ],
                                    80,
                                ),
                                flush=True,
                            )
            data[root.name][str(seed)] = result
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if collect(map(Path, sys.argv[1:])) != archive("site_rebase"):
        raise ValueError("Different counts")
