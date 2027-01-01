"""Run unchanged surface checks across all five collections and audit added detections."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_outline_cache import key
from .shared_pigment_report import recount
from .shared_residual_repair_report import differences
from .shared_silhouette_completion import Outline, gray, threshold
from .shared_texture_consistency import Consistency, Review, describe, surface


def add(rows, label, truth, predictions):
    for name, p in predictions.items():
        rows.setdefault(name, []).append(
            (label, truth.sum(), (truth & p).sum(), p.sum())
        )


def summary(prefix, rows):
    for name, group in rows.items():
        avg = np.mean(
            [
                200 * h / (a + p)
                for label, a, h, p in group
                if label == "structural_anomalies"
            ]
        )
        yield f"{prefix} {name} {recount(group)} {avg:.3f}"
        if "baseline" in rows:
            for line in differences(rows["baseline"], group):
                yield f"{prefix} change {name} {line}"


def run(root, cache):
    train = sorted(root.glob("train/good/*.png"))[:96]
    valid = sorted(root.glob("validation/good/*.png"))
    images = [read(p) for p in train + valid]
    n = len(train)
    samples = np.stack([surface(im) for im in images])
    features = [describe(im) for im in images[:n]]
    models = {seed: Consistency(features, seed) for seed in [42, 7]}
    reviews = {}
    for seed, model in models.items():
        maps = [model.maps(a) for a in features] + [
            model.maps(describe(im)) for im in images[n:]
        ]
        review = Review(samples[:n], maps[:n])
        review.calibrate(samples, maps)
        reviews[seed] = review
        yield f"{root.name} {seed} support {review.inside.mean():.4f} {review.peak:.1f}"
    del features, maps
    masks = {seed: {} for seed in models}
    combined = {seed: {} for seed in models}
    # Reuse the deterministic linear estimate only for the archived inventory branch.
    grays = [gray(im) for im in images]
    cut = threshold(grays[:n])
    if cut is not None:
        outline = Outline(grays[:n], cut, 42)
        outline.calibrate(grays)
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        shape = im.shape[:2]
        desc = describe(im)
        sample = surface(im)
        label = path.parent.name
        truth = (
            load_mask(root, label, path, shape)
            if label != "good"
            else np.zeros(shape, bool)
        )
        for seed, model in models.items():
            pred = reviews[seed].predict(sample, model.maps(desc), shape)
            add(masks[seed], label, truth, pred)
            if cut is None:
                continue
            prior = (
                np.unpackbits(
                    cache[key(f"{root.name} {seed}", path)], count=truth.size
                ).reshape(shape)
                > 0
            )
            base = outline.options(gray(im), prior)["linear_margin"]
            add(
                combined[seed],
                label,
                truth,
                dict(
                    baseline=base,
                    **{k: base if base.any() else v for k, v in pred.items()},
                ),
            )
    for seed in models:
        prefix = f"{root.name} {seed}"
        yield from summary(prefix + " alone", masks[seed])
        if combined[seed]:
            baseline = recount(combined[seed]["baseline"])
            old = (
                Path("shared_silhouette_completion_results.txt")
                .read_text()
                .splitlines()
            )
            if not any(
                line.startswith(f"{prefix} linear_margin {baseline} ") for line in old
            ):
                raise ValueError("Earlier outline mismatch")
            yield from summary(prefix + " added", combined[seed])


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, cache, *paths = sys.argv[1:]
    roots = list(map(Path, paths))
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    lines = []
    with np.load(cache) as data:
        for root in roots:
            for line in run(root, data):
                print(line, flush=True)
                lines.append(line)
    file = Path("shared_texture_consistency_results.txt")
    text = "\n".join(lines) + "\n"
    if mode == "write":
        file.write_text(text)
    elif mode != "verify" or text != file.read_text():
        raise ValueError("Report mismatch")
