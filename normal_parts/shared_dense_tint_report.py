"""Measure simulated tint localization with and without local texture evidence."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_dense_archive import write_masks
from .shared_aperture import opening
from .shared_dense_silhouette_report import report
from .shared_dense_tint import evaluate_group, fit, review
from .shared_palette_refine_report import load_prior, unpack
from .shared_rimloss import Footprint
from .shared_shade import groups, reference, samples, train


def evaluate(root, archives, save_to=None):
    healthy = list(map(read, sorted(root.glob("train/good/*.png"))[:96]))
    valid = list(map(read, sorted(root.glob("validation/good/*.png"))))
    test = sorted(root.glob("test/*/*.png"))
    held = len(healthy) + len(valid)
    fp = Footprint.learn(healthy, valid)
    if fp is None:
        raise ValueError("Missing stable footprint")
    holes = [opening(im, fp.depth > 0) for im in healthy]
    diameters = [2 * h.radius for h in holes if h is not None]
    if not diameters:
        raise ValueError("Missing scale estimate")
    width = round(np.median(diameters))
    ref = reference(healthy)
    classifiers = {seed: train(samples(healthy, seed), seed) for seed, _ in archives}
    measures = {seed: [] for seed in classifiers}

    def inspect(im):
        candidates = groups(im, ref)
        for seed, model in classifiers.items():
            measures[seed].append(
                evaluate_group(im, candidates, model, fp.depth, width)
            )

    for image in healthy + valid:
        inspect(image)
    for path in test:
        inspect(read(path))
    for seed, archive in archives:
        saved = load_prior(archive)
        prior = [
            unpack(saved[root.name, seed, str(p.relative_to(root))], fp.depth.shape)
            for p in test
        ]
        nets = {
            name: fit(healthy, ref, seed, fade=fade)
            for name, fade in [("sharp", False), ("faded", True)]
        }
        outputs = review(
            measures[seed], held, prior, lambda i: read(test[i]), ref, nets
        )
        for name, items in outputs.items():
            changed = [
                i
                for i, (old, new) in enumerate(zip(prior, items, strict=True))
                if not np.array_equal(old, new)
            ]
            yield f"{root.name} {seed} {name} changed {changed}"
        if save_to is not None:
            with lzma.open(
                save_to / f"shared_dense_tint_{seed}.txt.xz", "xt"
            ) as stream:
                write_masks(root, seed, outputs["combined"], stream)
        yield from report(root, seed, test, outputs)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    args = sys.argv[2:]
    destination = None
    if args[:1] == ["--save-to"]:
        destination = Path(args[1])
        args = args[2:]
    archives = [
        (int(seed), path) for seed, path in zip(args[::2], args[1::2], strict=True)
    ]
    for line in evaluate(Path(sys.argv[1]), archives, destination):
        print(line, flush=True)
