"""Measure stroke reweighting on box predictions and held-out patch exercises."""

import sys
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import shared_stroke_rank as stroke
from .data import read
from .shared_pigment_report import recount
from .shared_stroke_weights import Weighted, signals
from .shared_surface_shading import parts_for
from .shared_texture_consistency_report import add


@torch.no_grad()
def clean(net, images, seed):
    rng = np.random.default_rng(seed)
    for im in images:
        crops = []
        for _ in range(4):
            y, x = rng.integers(np.array(im.shape[:2]) - 96 + 1)
            crops.append(im[y : y + 96, x : x + 96])
        maps = net(stroke.threadinput(crops))[:, 0].numpy()
        for crop, z in zip(crops, maps, strict=True):
            yield stroke.describe(crop, z)


def methods(net, pairs, train, valid, seed):
    base = stroke.Review.fit(net, pairs, train + valid, seed)
    return {
        "previous": lambda cs, shape: base.masks(cs, shape)[-1],
        "unconstrained": Weighted.calibrate(base, pairs, train, valid, 0),
        "regularized": Weighted.calibrate(base, pairs, train, valid),
    }


def adapted(models, healthy, examples, seed):
    """Separate threshold calibration, weight fitting and retraining the mark classifier."""
    healthy = list(healthy)
    examples = list(examples)
    review = models["regularized"]
    reference = torch.cat([signals(review.base.ranker, cs) for cs in healthy])
    if not len(reference):
        return models
    out = models.copy()
    for name, w in [("local_fixed", torch.ones(3)), ("local_learned", review.weights)]:
        out[name] = replace(
            review, weights=w, limit=float((reference * w).sum(1).max())
        )
    out["refit_weights"] = Weighted.calibrate(review.base, examples, healthy, [])
    # Use one crop per training photo for ranker negatives.
    # All four crops per photo still contribute to calibration.
    ordered = [cs for offset in range(4) for cs in healthy[offset::4]]
    base = stroke.Review.fit(review.base.net, examples, ordered, seed)
    if base is not None:
        out["refit_ranker"] = lambda cs, shape: base.masks(cs, shape)[-1]
        out["refit_both"] = Weighted.calibrate(base, examples, healthy, [])
    return out


def predict(models, cs, shape):
    return {
        name: (obj.mask if isinstance(obj, Weighted) else obj)(cs, shape)
        for name, obj in models.items()
    }


def exercise(models, examples, healthy, seed, name):
    scores = []
    for cs, m in examples:
        if m.any():
            scores.append(
                [
                    200 * (p & m).sum() / (p.sum() + m.sum())
                    for p in predict(models, cs, m.shape).values()
                ]
            )
    false = np.sum(
        [[p.any() for p in predict(models, cs, (48, 48)).values()] for cs in healthy], 0
    )
    for key, v, f in zip(models, np.stack(scores).T, false, strict=True):
        yield f"{seed} {name} {key} {len(v)} {np.count_nonzero(v)} {v.mean():.3f} {len(healthy)} {f}"


def benchmark(root, seed, models, lookup, audit=None):
    rows = {}
    for path in sorted(root.glob("test/*/*.png")):
        prior, cs = lookup(path)
        results = dict.fromkeys(models, prior)
        if not prior.any():
            shape = tuple((d + 1) // 2 for d in prior.shape)
            results = {
                k: cv.resize(p.astype("f"), prior.shape[::-1]) > 0.5
                for k, p in predict(models, cs, shape).items()
            }
        if audit is not None:
            audit(path, results)
        label = path.parent.name
        truth = (
            np.zeros_like(prior, bool)
            if label == "good"
            else load_mask(root, label, path, prior.shape)
        )
        add(rows, label, truth, results)
    for k, group in rows.items():
        avg = np.mean(
            [
                200 * h / (a + p)
                for label, a, h, p in group
                if label == "structural_anomalies"
            ]
        )
        yield f"{seed} benchmark {k} {recount(group)} {avg:.3f}"


def run(roots, seed):
    if len(roots) != 5 or len(set(roots)) != 5:
        raise ValueError("Provide five distinct roots in evaluation order")
    paths = [sorted(r.glob("train/good/*.png")) for r in roots]
    originals = [np.stack([read(p) for p in ps[:96]]) for ps in paths]
    held = [[read(p) for p in sorted(r.glob("validation/good/*.png"))] for r in roots]
    for j, root in enumerate(roots):
        valid = np.stack(held[j])
        if not parts_for(originals[j], valid, seed):
            continue
        model = stroke.Inspector.learn(
            [v for i, v in enumerate(originals) if i != j],
            originals[j],
            valid,
            seed,
            extra=map(read, paths[j][96:]),
        )
        net = model.review.net

        def describe(im, net=net):
            return stroke.describe(im, stroke.response(net, im))

        train = [describe(read(p)) for p in paths[j]]
        calibration = list(map(describe, valid))
        pairs = list(stroke.synth(net, originals[j], seed + 1000))
        models = methods(net, pairs, train, calibration, seed)

        def lookup(path, model=model, describe=describe):
            image = read(path)
            prior = model.base.predict(image)
            return prior, [] if prior.any() else describe(image)

        yield from benchmark(root, seed, models, lookup)
        for other, images, bank in zip(roots, held, originals, strict=True):
            yield from exercise(
                adapted(
                    models,
                    clean(net, bank, seed + 7000),
                    stroke.synth(net, bank, seed + 8000),
                    seed,
                ),
                stroke.synth(net, images, seed + 5000),
                list(clean(net, images, seed + 6000)),
                seed,
                other.name,
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[2:])), int(sys.argv[1])):
        print(line, flush=True)
