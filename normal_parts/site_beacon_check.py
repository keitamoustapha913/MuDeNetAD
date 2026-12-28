"""Compare localization consistency on healthy images under camera motion."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .peak_set import gradient, vote_field
from .site_beacon import centers, crops, fit, gray, responses, search
from .site_pose_check import transform
from .site_route import discover_route, peaks_at
from .site_zoom_centers import errors


def smooth(im, r):
    m = vote_field(gradient(im), r)
    return cv.resize(m, gray(im, r).shape[::-1], interpolation=cv.INTER_AREA)


def measurements(raw, edited, mats, r):
    expected = raw @ mats[:, :, :2].transpose(0, 2, 1) + mats[:, None, :, 2]
    e = errors(expected, edited, 1.0)
    return np.round([e.mean(), np.quantile(e, 0.9), e.max(), (e > r).sum()], 3).tolist()


def baselines(images, pop):
    r, k = pop.radius, pop.count
    points = peaks_at(images, r, k)[:, :, 1:]
    maps = [smooth(im, r) for im in images]
    return {
        "raw": points,
        "smooth": np.stack(
            [centers(m, p, r) for m, p in zip(maps, points, strict=True)]
        ),
    }


def check(roots, *, separate=False):
    groups = []
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        mode, pop, _ = discover_route(train, val)
        print(root.name, mode, pop.radius, pop.count, flush=True)
        if mode == "spatial":
            continue
        points = peaks_at(train, pop.radius, pop.count)[:, :, 1:]
        groups.append((root.name, pop, train, val, points))
    if not groups:
        raise ValueError("No recurring components")
    models = {}
    for seed in (42,) if separate else (42, 7):
        sets = [crops(train, p, pop.radius, seed) for _, pop, train, _, p in groups]
        if separate:
            for group, samples in zip(groups, sets, strict=True):
                models["trained-on-" + group[0]] = fit([samples], seed)
        else:
            models[f"shared-{seed}"] = fit(sets, seed)
        print("trained", seed, flush=True)
    for name, pop, _, val, _ in groups:
        photos = list(val)
        motions = {}
        for s in (16, 73):
            rng = np.random.default_rng(s)
            ims, mats = zip(*(transform(im, rng) for im in val), strict=True)
            motions[s] = slice(len(photos), len(photos) + len(val)), np.stack(mats)
            photos.extend(ims)
        methods = baselines(photos, pop)
        r, k = pop.radius, pop.count
        for label, net in models.items():
            maps = responses(net, photos, r)
            methods[label] = np.stack(
                [centers(m, p, r) for m, p in zip(maps, methods["raw"], strict=True)]
            )
            methods["search-" + label] = np.stack([search(m, r, k) for m in maps])
        for method, points in methods.items():
            for s, (sl, mats) in motions.items():
                print(
                    name,
                    method,
                    s,
                    measurements(points[: len(val)], points[sl], mats, r),
                    flush=True,
                )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument(
        "--separate",
        action="store_true",
        help="train one network per collection and test each on all collections",
    )
    args = parser.parse_args()
    check(args.roots, separate=args.separate)
