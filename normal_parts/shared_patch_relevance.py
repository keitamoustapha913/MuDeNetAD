"""Measure where a healthy variant predicts local material better than the full set."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import shared_patch_material as m


def observations(root, ref, split):
    paths = sorted(root.glob(split + "/*.png"))
    if split == "train/good":
        paths = paths[192:288]
    for path in paths:
        im = m.read(path)
        patch = m.describe(im)
        yield (
            path,
            im.shape[:2],
            ref.encode(patch),
            patch[..., 1:3].mean((0, 1)),
            m.frame(im, 160),
        )


def reliability(errors):
    """Fraction of held-out squared error removed by the variant, bounded by zero and one."""
    baseline, variant = errors
    return np.maximum(0, (baseline - variant) / np.maximum(baseline, 1e-8))


def learn(ref, observations):
    errors = [np.zeros((2, *mu.shape[:2]), "f") for mu, _ in ref.normal]
    for _, _, ids, chroma, _ in observations:
        selected = ref.select(ids, chroma)
        for err, actual, (a, _), (b, _) in zip(
            errors,
            m.fractions(ids, len(ref.prototypes)),
            ref.normal,
            selected,
            strict=True,
        ):
            for dest, mean in zip(err, (a, b), strict=True):
                dest += np.square(actual - mean).sum(-1)
    return [reliability(e)[..., None] for e in errors], errors


def blend(base, group, w):
    a, s = base
    b, t = group
    mean = a + w * (b - a)
    variance = (1 - w) * s * s + w * t * t + w * (1 - w) * (a - b) ** 2
    return mean, np.sqrt(variance)


def alternatives(ref, selected, weights):
    yield "mix", ref.normal
    yield "context", selected
    # Change one input at a time to isolate the role of the variance.
    yield (
        "center",
        [(b, s) for (_, s), (b, _) in zip(ref.normal, selected, strict=True)],
    )
    yield "scale", [(a, t) for (a, _), (_, t) in zip(ref.normal, selected, strict=True)]
    yield (
        "learned",
        [blend(a, b, w) for a, b, w in zip(ref.normal, selected, weights, strict=True)],
    )


def fields(refs, models, weights, ids, chroma, image):
    palette, ref = refs
    colors = palette.features(image)
    result = {(s, "shared"): color(colors) for s, (color, _) in models.items()}
    for key, normal in alternatives(ref, ref.select(ids, chroma), weights):
        feat = m.differences(ids, len(ref.prototypes), normal)
        for s, (_, net) in models.items():
            result[s, key] = net(feat)
    return result


def reference_choice(errors):
    """Choose one reference before calibration, using only healthy training errors."""
    return "context" if all(a.sum() > b.sum() for a, b in errors) else "mix"


def compare(root, refs, models):
    ref = refs[1]
    weights, errors = learn(ref, observations(root, ref, "train/good"))
    choice = reference_choice(errors)
    yield f"consistent {choice}"
    for side, w, e in zip((1, 5, 13, 31), weights, errors, strict=True):
        a, b = e.sum((1, 2))
        gain = float((a - b) / max(a, 1e-8))
        yield f"window {side} gain {gain:.6f} weight {w.mean():.6f} positive {(w > 0).mean():.6f}"
    limits = {}
    for _, _, *inputs in observations(root, ref, "validation/good"):
        for key, z in fields(refs, models, weights, *inputs).items():
            limits[key] = max(limits.get(key, 0.0), float(z.max()))
    results = {}
    labels = []
    peaks = {key: [] for key in limits}
    for path, shape, *inputs in observations(root, ref, "test/*"):
        label = path.parent.name
        labels.append(label)
        gt = (
            np.zeros(shape, bool)
            if label == "good"
            else load_mask(root, label, path, shape)
        )
        masks = {}
        for key, z in fields(refs, models, weights, *inputs).items():
            peaks[key].append(float(z.max()))
            masks[key] = m.outline(z, limits[key], shape)
        for seed in models:
            masks[seed, "consistent"] = masks[seed, choice]
        for (s, key), mask in masks.items():
            results.setdefault((s, key), []).append(m.statistics(mask, gt))
            if key != "shared":
                results.setdefault((s, "plus_" + key), []).append(
                    m.statistics(mask | masks[s, "shared"], gt)
                )
    for (s, key), limit in limits.items():
        values = np.array(peaks[s, key])
        logical = values[np.array(labels) == "logical_anomalies"]
        yield f"peak {key}_{s} limit {limit:.5f} logical_max {logical.max():.5f} alarms {(logical > limit).sum()}"
    for group in ("logical", "structural", "combined"):
        ids = [
            i
            for i, name in enumerate(labels)
            if group == "combined" or name in ("good", group + "_anomalies")
        ]
        subset = {key: [rows[i] for i in ids] for key, rows in results.items()}
        for (s, key), rows in subset.items():
            yield f"{key}_{s} {group} {m.summarize(rows, subset[s, 'shared'])}"


def run(roots):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Expected five different collections")
    refs, colors, groups = zip(*(m.collect(root) for root in roots), strict=True)
    models = {s: (m.fit(colors, s), m.fit(groups, s)) for s in (42, 7)}
    for root, pair in zip(roots, refs, strict=True):
        if not pair[1].groups:
            yield f"{root.name} no_variants"
            continue
        for line in compare(root, pair, models):
            yield f"{root.name} {line}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[1:]))):
        print(line, flush=True)
