"""Measure spatial agreement on a fixed population across five training starts."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .site_inventory_audit import SOURCES, load
from .site_palette_agreement import confirmed_region
from .site_pooled_patch import Envelope, examples, scores, transfer
from .site_pooled_patch_check import images


def population(runs):
    """Include healthy photos and the union of complete misses, even nonempty ones."""
    return [
        k
        for k in runs[42]
        if k.startswith("good/") or any(not row[k][1] for row in runs.values())
    ]


def study(roots):
    if (
        len(roots) != len(SOURCES)
        or {r.name for r in roots} != set(SOURCES)
        or len({r.resolve() for r in roots}) != len(roots)
    ):
        raise ValueError("Provide each distinct collection exactly once")
    sources = {s: {} for s in (42, 7, 13, 61, 123)}
    candidates = {}
    for root in roots:
        train = list(images(sorted((root / "train/good").glob("*.png"))))
        ref = Envelope.learn(train[:-48], surround=True, relative=True)
        base = Envelope(ref.low, ref.high, ref.scale)
        for seed, source in sources.items():
            source[root] = examples(base, train[-48:], seed, paired=True)

        def local(im, ref=ref):
            return cv.blur(ref.inputs(im)[:, :, 16], (3, 3))

        validation = list(images(sorted((root / "validation/good").glob("*.png"))))
        threshold = max(local(im).max() for im in train[-48:] + validation)
        runs = load(Path(__file__).resolve().parents[1] / SOURCES[root.name])
        keys = population(runs)
        keep = []
        for key in keys:
            path = root / "test" / (key + ".png")
            im = read(path, 320)
            m = local(im)
            if m.max() > threshold:
                keep.append((path, m, base.inputs(im)))
        candidates[root] = base, keep, threshold
        print("population", root.name, len(keys), len(keep), flush=True)
    for root, (base, keep, threshold) in candidates.items():
        if not keep:
            continue
        nets = [transfer(source, root, seed) for seed, source in sources.items()]
        limits = np.full(len(nets), -np.inf)
        for im in images(sorted((root / "validation/good").glob("*.png"))):
            x = base.inputs(im)
            limits = np.maximum(limits, [scores(x, n)[1].max() for n in nets])
        for path, m, x in keep:
            for seed, net, limit in zip(sources, nets, limits, strict=True):
                neural = scores(x, net)[1]
                region = confirmed_region(m, threshold, neural, -np.inf)
                if not region.any():
                    continue
                shape = read(path).shape[:2]
                mask = (
                    cv.resize(
                        region.astype(np.uint8),
                        shape[::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                )
                group = path.parent.name
                truth = (
                    load_mask(root, group, path, shape)
                    if group != "good"
                    else np.zeros(shape, bool)
                )
                print(
                    "spatial",
                    root.name,
                    group,
                    path.stem,
                    seed,
                    "above_limit",
                    bool(neural.max() > limit),
                    int(mask.sum()),
                    int(truth.sum()),
                    int((mask & truth).sum()),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    study(parser.parse_args().roots)
