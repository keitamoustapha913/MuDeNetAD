"""Measure camera perturbations separately from the original benchmark."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .extent_mass_results import read as archive
from .five_product_audit import metrics
from .site_mass import learn
from .site_pose import Pose, align, offsets_for
from .site_route import discover_route, peaks_at

METHODS = ("fixed", "uniform", "lmeds", "learned")


def transform(im, rng, factor=1):
    center = np.array(im.shape[1::-1]) / 2 - 0.5
    mat = cv.getRotationMatrix2D(
        tuple(center), rng.uniform(-4, 4), rng.uniform(0.96, 1.04)
    )
    mat[:, 2] += rng.uniform(-14, 14, 2) * factor
    return cv.warpAffine(
        im, mat, im.shape[1::-1], borderMode=cv.BORDER_REFLECT_101
    ), mat


def locations(pose, rows, method):
    c = pose.centers
    if method == "lmeds":
        out = []
        for x in offsets_for(c, rows):
            mat = cv.estimateAffinePartial2D(c, c + x, method=cv.LMEDS)[0]
            out.append(c if mat is None else cv.transform(c[None], mat)[0])
        return np.stack(out)
    return pose.locations(rows, method)


def assess(root, pose, model, paths):
    records = {label: {m: {} for m in METHODS} for label in ("original", "moved")}
    rng = np.random.default_rng(16)
    for p in paths:
        im = read(p)
        key = p.parent.name + "/" + p.stem
        truth = (
            load_mask(root, p.parent.name, p, im.shape[:2])
            if p.parent.name != "good"
            else np.zeros(im.shape[:2], bool)
        )
        views = [("original", im, truth)]
        if p.parent.name != "structural_anomalies":
            shifted, m = transform(im, rng)
            views.append(
                (
                    "moved",
                    shifted,
                    cv.warpAffine(
                        truth.astype("uint8"),
                        m,
                        truth.shape[::-1],
                        flags=cv.INTER_NEAREST,
                    )
                    > 0,
                )
            )
        for label, image, target in views:
            rows = peaks_at([image], pose.radius, len(pose.centers))
            for method in METHODS:
                occ = model
                if method != "fixed":
                    est = locations(pose, rows, method)[0]
                    occ = align(model, pose.matrix(est))
                mask = occ.predict(image)[2]
                records[label][method][key] = [
                    int(target.sum()),
                    int((target & mask).sum()),
                    int(mask.sum()),
                ]
    return records


def collect(roots):
    data = {}
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        mode, pop, c = discover_route(train, val)
        print(root.name, mode, flush=True)
        data[root.name] = None
        if mode != "stationary":
            continue
        baseline = archive("site_frame")[root.name]
        data[root.name] = {}
        paths = sorted(root.glob("test/*/*.png"))
        for seed in (42, 7):
            pose = Pose.learn(train, c, pop.radius, seed)
            model = learn(train, c, seed, True, True)
            records = assess(root, pose, model, paths)
            if records["original"]["fixed"] != {
                k: v[str(seed)][0] for k, v in baseline.items()
            }:
                raise ValueError("Different starting predictions")
            for label, options in records.items():
                for method, rows in options.items():
                    print(
                        seed,
                        label,
                        method,
                        metrics(
                            [
                                (k.split("/")[0], v)
                                for k, v in rows.items()
                                if not k.startswith("structural")
                            ],
                            80,
                        ),
                        flush=True,
                    )
            data[root.name][str(seed)] = records
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if collect(map(Path, sys.argv[1:])) != archive("site_pose"):
        raise ValueError("Different registered counts")
