"""Audit repeated-length proposals from inferred head points before other reviews."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from . import extent_sets, site_endpoint_circle as circle
from . import site_endpoint_search as local
from . import site_profile_completion as profiles
from . import site_profile_direction as direction
from . import site_profile_views as views
from .data import load_normals, read


def observations(train, images, seed):
    sizes = extent_sets.modes([extent_sets.proposals(im) for im in train[::3]])
    detector, pairs, selected = profiles.fit(train, sizes, seed)
    scale = detector[3]
    spans = np.linalg.norm(pairs[:, :, 1] - pairs[:, :, 0], axis=2)
    expected = np.rint(np.median(spans, axis=0) / scale * 10 - 1.5).astype(int)
    ranker = views.fit(
        (
            (im, views.observe(im, detector), pair)
            for im, pair in zip(selected, pairs, strict=True)
        ),
        seed,
    )
    orient = direction.direction(selected, pairs, scale, seed)
    nets = [
        local.fit(selected, pairs, scale, expected, seed, distant_negatives=distant)
        for distant in (False, True)
    ]
    records = views.collect(((im, views.observe(im, detector)) for im in images), ranker)[1]
    return detector, expected, orient, nets, records


def counts(mask, target):
    if mask is None:
        return None
    return int(mask.sum()), int(target.sum()), int((mask & target).sum())


def offsets(validation, detector, orient, nets, sizes):
    """Move each reference point along and across its axis in both directions."""
    scale = detector[3]
    pairs = [
        (im, pair)
        for im in validation
        if (pair := profiles.dense.teachers(im, sizes)) is not None
    ]
    for distance in (0, 0.25, 0.5):
        errors = []
        for image, pair in pairs:
            start, end = pair.transpose(1, 0, 2)
            axis = end - start
            unit = axis / np.linalg.norm(axis, axis=1, keepdims=True)
            normal = unit[:, ::-1] * [1, -1]
            for shift in ([unit, -unit, normal, -normal] if distance else [unit]):
                grid = np.zeros((2, 49, 6, 2))
                grid[:, 24, 5] = start + unit * scale * 0.65 + shift * distance * scale
                row = []
                for method, net in zip((local, circle), nets, strict=True):
                    lengths, axes = method.measure(
                        image, (None, None, grid), scale, orient, net
                    )
                    tips = axes[np.arange(2), 24, lengths]
                    row.append(np.linalg.norm(tips - end, axis=1))
                errors.extend(np.column_stack(row))
        if errors:
            values = np.stack(errors)
            print("Offset", distance, len(values), values.mean(0), (values < scale).sum(0))


def audit(root, seeds):
    train = load_normals(root / "train/good")
    paths = sorted((root / "validation/good").glob("*.png"))
    n = len(paths)
    paths.extend(sorted((root / "test").glob("*/*.png")))
    images = list(map(read, paths))
    for seed in seeds:
        detector, expected, orient, nets, records = observations(train, images, seed)
        print("Seed", seed, "images", len(records))
        sizes = extent_sets.modes([extent_sets.proposals(im) for im in train[::3]])
        offsets(images[:n], detector, orient, nets, sizes)
        guarded = circle.calibrated(records[:n], expected)
        for path, im, rec in zip(paths, images, records, strict=True):
            proposals = [
                local.review(im, rec, detector, orient, net, expected, measure_fn=fn)
                for net, fn in zip(nets, [local.measure, circle.measure], strict=True)
            ]
            proposals.append(guarded(im, rec, detector, orient, nets[1], expected))
            if all(p is None for p in proposals):
                continue
            category = path.parent.name
            target = (
                np.zeros(im.shape[:2], bool)
                if category == "good"
                else load_mask(root, category, path, im.shape[:2])
            )
            print(path.relative_to(root), [counts(p, target) for p in proposals])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 7])
    args = parser.parse_args()
    cv.setNumThreads(1)
    audit(args.root, args.seeds)
