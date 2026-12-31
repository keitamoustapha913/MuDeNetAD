"""Learn whether a discovered interface is present by contrasting nearby material."""

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn

from divider_edges import fit_edges, outline
from divider_motion import strips
from normal_parts import site_divider_context as context
from normal_parts.live_grid import restore, shrink


def neighbors(regions, shape, sign):
    result = []
    for axis, span, strip in regions:
        step = sign * (strip.stop - strip.start)
        lo = strip.start + step
        hi = strip.stop + step
        if lo < 0 or hi > shape[1 - axis]:
            return None
        result.append((axis, span, slice(lo, hi)))
    return result


def normalized(raw, reference):
    scale = np.median(np.ptp(reference, axis=-1), axis=(-2, -1), keepdims=True)[
        ..., None
    ]
    return (raw - raw.min(-1, keepdims=True)) / np.maximum(scale, 1)


@torch.random.fork_rng(devices=[])
def contrastive(real, negative, seed, *, ordered=False):
    torch.manual_seed(seed)
    x = torch.from_numpy(normalized(real, real).reshape(-1, *real.shape[-2:]))
    y = torch.from_numpy(
        np.concatenate([normalized(other, real) for other in negative]).reshape(
            -1, *real.shape[-2:]
        )
    )
    net = nn.Sequential(nn.Linear(x.shape[-1], 16), nn.SiLU(), nn.Linear(16, 1))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.005)

    def scores(view):
        return net(view if ordered else view.sort(-1).values).mean(-2).squeeze(-1)

    for _ in range(250):
        good = x[torch.randint(len(x), (128,))]
        absent = y[torch.randint(len(y), (128,))]
        loss = (
            nn.functional.softplus(-scores(good)).mean()
            + nn.functional.softplus(scores(absent)).mean()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        limit = min(0.0, float(scores(x).min()))

    @torch.no_grad()
    def missing(raw):
        return scores(torch.from_numpy(normalized(raw, raw))).numpy() < limit

    return missing


@dataclass
class Presence:
    regions: list
    missing: object
    decode: object

    @classmethod
    def fit(cls, train, valid, axes, seed):
        regions = list(strips(axes))
        adjacent = [neighbors(regions, train.shape[1:3], sign) for sign in (-1, 1)]
        if not regions or any(a is None for a in adjacent):
            return None

        def read(images, locations):
            return np.stack([context.raw_profiles(im, locations) for im in images])

        raw = read(train, regions)
        held = read(valid, regions)
        detect = contrastive(raw, [read(train, r) for r in adjacent], seed)
        if detect(raw).any() or detect(held).any():
            return None
        decode = fit_edges(context.normalize(raw), context.normalize(held[::2]), seed)[
            0
        ]
        return cls(regions, detect, decode)

    def predict(self, image):
        raw = context.raw_profiles(image, self.regions)
        weak = self.missing(raw)
        if not weak.any():
            return np.zeros(image.shape[:2], bool)
        edges = self.decode(context.normalize(raw), weak)
        mask = outline(image.shape[:2], self.regions, weak, edges)
        return np.zeros(image.shape[:2], bool) if mask is None else mask


@dataclass
class LearnedGrid:
    original: object
    detector: Presence

    def predict(self, image, prior=None):
        # The third output contains the classified objects before wall alarms.
        objects = self.original.occupancy[0](shrink(image))[2]
        proposed = restore(objects, image.shape[:2]) | self.detector.predict(image)
        return replace(self.original, occupancy=None).predict(
            image, proposed if proposed.any() else prior
        )


def install(scene, train, valid, seed):
    """Replace only the gap decision, keeping count, shape and damage checks."""
    original = scene.grid
    if original is None or original.occupancy is None:
        return scene
    axes = [np.asarray(a) for a in original.occupancy[1]["axes"]]
    model = Presence.fit(train, valid, axes, seed)
    if model is None:
        return scene
    return replace(scene, grid=LearnedGrid(original, model))


def fit_scenes_with_presence(roots, seed):
    from normal_parts.data import load_normals
    from normal_parts.live_scene import fit_scenes

    for root, scene in zip(roots, fit_scenes(roots, seed), strict=True):
        if scene.grid is None or scene.grid.occupancy is None:
            yield scene
        else:
            yield install(
                scene,
                load_normals(root / "train/good"),
                load_normals(root / "validation/good"),
                seed,
            )


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    import cv2 as cv

    from normal_parts.live_evaluate import report
    from normal_parts.live_inventory_check import measure

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    if len({root.name for root in args.roots}) != len(args.roots):
        parser.error("Use distinct collection names")
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    models = fit_scenes_with_presence(args.roots, args.seed)
    rows = {
        root.name: measure(root, model)
        for root, model in zip(args.roots, models, strict=True)
    }
    print(json.dumps({"seed": args.seed, **report(rows)}, allow_nan=False))
