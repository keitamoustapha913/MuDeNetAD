"""Compare normal-image search regions on identical dense neural responses."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import change_regions, rare_surface, shared_edges
from .data import read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS
from .surface_coherence import describe, field

MODES = ("current", "matched", "occasional", "expanded", "full")


def regions(root, masks):
    paths = sorted((root / "train/good").glob("*.png"))
    train = np.stack([read(p) for i, p in enumerate(paths) if i % 5])
    shape = train.shape[1:3]
    current = np.logical_or.reduce([*masks, np.zeros(shape, bool)])
    occasional = rare_surface.predict(train)
    matched = rare_surface.matched_area(
        rare_surface.excursion(change_regions.views(train)), shape, int(current.sum())
    )
    return dict(
        zip(
            MODES,
            (current, matched, occasional, current | occasional, np.ones(shape, bool)),
            strict=True,
        )
    )


def response(im, models):
    a = describe(im, True)
    support = np.ones(a.shape[:2], bool)
    return {s: field(model, a, support, 1) for s, model in models.items()}


def maps(raw, mask):
    support = mask[::3, ::3]
    if support.shape != raw.shape:
        raise ValueError("Inconsistent image grid")
    return [cv.blur(raw * support, (k, k)) * support for k in shared_edges.WINDOWS]


def outlines(score, mask):
    peak = np.unravel_index(score.argmax(), score.shape)
    if score[peak] <= 0:
        raise ValueError("Empty candidate")
    for fraction in (0.6, 0.3):
        _, lab = cv.connectedComponents(np.uint8(score >= fraction * score[peak]))
        # Grid samples correspond to input pixels (3*y,3*x) for every region.
        y, x = np.indices(mask.shape)
        yield mask & (
            lab[
                ((y + 1) // 3).clip(max=score.shape[0] - 1),
                ((x + 1) // 3).clip(max=score.shape[1] - 1),
            ]
            == lab[peak]
        )


def calibration(data, masks):
    limits = {}
    for group in ("reserve", "cal"):
        for key, outputs in data.items():
            if not key.startswith(group + "/"):
                continue
            for seed, raw in outputs.items():
                for mode, mask in masks.items():
                    peaks = np.array([float(f.max()) for f in maps(raw, mask)])
                    k = seed, mode, group
                    limits[k] = np.maximum(limits.get(k, 0), peaks)
    return {
        m: {
            s: np.stack([limits[s, m, g] for g in ("reserve", "cal")])[:, None, :]
            for s in ("42", "7")
        }
        for m in masks
    }


def proposals(raw, mask, limits):
    for j, f in enumerate(maps(raw, mask)):
        v = float(f.max())
        if v > limits[:, 0, j].min():
            yield 0, j, v, list(outlines(f, mask))


def background(data):
    """Estimate typical local response strength on two disjoint healthy sets."""
    scales = {}
    for group in ("reserve", "cal"):
        healthy = [
            outputs for key, outputs in data.items() if key.startswith(group + "/")
        ]
        if not healthy:
            raise ValueError("Missing normal reference")
        scales[group] = {}
        for seed in ("42", "7"):
            energy = np.mean([row[seed] ** 2 for row in healthy], axis=0)
            scales[group][seed] = np.sqrt(cv.blur(energy, (3, 3)))
    return scales


def normalize(scales, outputs, group):
    # Each reference photo uses the other set. Test photos use both estimates.
    refs = [a for name, a in scales.items() if group != name]
    return {
        s: raw / (1 + np.mean([ref[s] for ref in refs], axis=0))
        for s, raw in outputs.items()
    }


def adjusted(data):
    scales = background(data)
    return {k: normalize(scales, row, k.split("/")[0]) for k, row in data.items()}


def inspector(models, reference, mask, seed, policy, *, adapt=False):
    """Fit thresholds once using only held-out responses, then accept raw images."""
    healthy = {
        k: v for k, v in reference.items() if k.split("/")[0] in ("cal", "reserve")
    }
    scales = background(healthy) if adapt else None
    if adapt:
        healthy = {
            k: normalize(scales, row, k.split("/")[0]) for k, row in healthy.items()
        }
    limits = calibration(healthy, {"region": mask})["region"]

    def predict(im, previous):
        if previous.any():
            return previous
        outputs = response(im, models)
        if adapt:
            outputs = normalize(scales, outputs, "test")
        options = {s: proposals(raw, mask, limits[s]) for s, raw in outputs.items()}
        selected = shared_edges.select(limits, options, seed, policy)
        return previous if selected is None else selected

    return predict


def collect(root, masks, data):
    limits = calibration(data, masks)
    result = {
        mode: {s: {"limits": a.tolist(), "images": {}} for s, a in seeds.items()}
        for mode, seeds in limits.items()
    }
    for key, outputs in data.items():
        group, stem = key.split("/")
        if group not in GROUPS:
            continue
        truth = None
        for mode, mask in masks.items():
            for seed, raw in outputs.items():
                items = list(proposals(raw, mask, limits[mode][seed]))
                if not items:
                    continue
                if truth is None:
                    path = root / "test" / group / (stem + ".png")
                    truth = (
                        np.zeros_like(mask)
                        if group == "good"
                        else load_mask(root, group, path, mask.shape)
                    )
                result[mode][seed]["images"][key] = [
                    int(truth.sum()),
                    [
                        [i, j, v, [count(a, truth)[1:] for a in pair]]
                        for i, j, v, pair in items
                    ],
                ]
    return {"areas": {k: int(m.sum()) for k, m in masks.items()}, "records": result}


def observations(root, models, *, healthy_only=False):
    files = {
        "reserve": sorted((root / "train/good").glob("*.png"))[::5],
        "cal": sorted((root / "validation/good").glob("*.png")),
    }
    if not healthy_only:
        files.update({g: sorted((root / "test" / g).glob("*.png")) for g in GROUPS})
    return {
        g + "/" + p.stem: response(read(p), models)
        for g, paths in files.items()
        for p in paths
    }


def learn(roots, seed):
    """Fit the supplemental inspector for each reference set without reading test data."""
    if seed not in (42, 7):
        raise ValueError("Expected one of the two trained seeds")
    roots = tuple(roots)
    discovered, models = shared_edges.fit(roots)
    predictors = {}
    for root in roots:
        if not discovered[root]:
            predictors[root] = lambda image, previous: previous
            continue
        mask = regions(root, discovered[root])["expanded"]
        reference = observations(root, models, healthy_only=True)
        predictors[root] = inspector(
            models, reference, mask, seed, "agreement", adapt=True
        )
    return predictors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--adapt", action="store_true")
    args = parser.parse_args()
    roots = args.roots
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    discovered, models = shared_edges.fit(roots)
    results = {}
    for r in roots:
        data = observations(r, models)
        results[r.name] = collect(
            r, regions(r, discovered[r]), adjusted(data) if args.adapt else data
        )
        del data
    print(json.dumps(results, allow_nan=False, separators=(",", ":")))
