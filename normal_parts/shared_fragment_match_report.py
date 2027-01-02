"""Measure reference choice against single-method controls on identical edits."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_fragment_extent import LEVELS, Previous, Ranker, bank, resize
from .shared_fragment_extent_report import evaluate, live
from .shared_fragment_match import Appearance, Joint, Spatial, examples, practice

METHODS = {
    "prior": Ranker,
    "appearance": Appearance,
    "spatial": Spatial,
    "joint": Joint,
}


def subset(pair, method):
    """Extract one reference's six growth levels and its own twelve features."""
    if method is Joint:
        return pair
    x, y = pair
    j = (Ranker, Appearance, Spatial).index(method)
    width = x.shape[-1] // 3
    ids = [0, *range(1 + j * len(LEVELS), 1 + (j + 1) * len(LEVELS))]
    return np.take(x[..., width * j : width * (j + 1)], ids, axis=-2), np.take(
        y, ids, axis=-1
    )


class Comparison:
    def __init__(self, groups, seed):
        self.models = {
            name: method.learn([subset(g, method) for g in groups], seed)
            for name, method in METHODS.items()
        }

    def options(self, image, images, warning):
        return {
            name: model.options(image, images, warning)["learned"]
            for name, model in self.models.items()
        }

    def challenge(self, root, seed, images, valid):
        if len(valid) < 2:
            raise ValueError(
                "At least two validation images required for separate donors"
            )
        for separate, irregular in (
            (False, False),
            (False, True),
            (True, False),
            (True, True),
        ):
            rng = np.random.default_rng(seed + 100)
            rows = []
            for i, image in enumerate(valid):
                donor = resize(valid[(i + 1) % len(valid)]) if separate else None
                pair = practice(
                    Joint,
                    images,
                    rng,
                    resize(image),
                    irregular=irregular,
                    donor_image=donor,
                )
                row = []
                for name, model in self.models.items():
                    x, y = subset(pair, METHODS[name])
                    row.append(y[model.choose(x)])
                rows.append([*row, max(pair[1])])
            kind = "shifted" if irregular else "tinted"
            if separate:
                kind = "separate_" + kind
            print(
                seed,
                root.name,
                kind,
                len(rows),
                *[f"{v:.3f}" for v in np.mean(rows, 0) * 100],
                file=sys.stderr,
                flush=True,
            )


def run(roots, seed, cache=None):
    baseline = {
        row[1]: row
        for row in (
            line.split()
            for line in Path(f"shared_fragment_extent_{seed}.txt")
            .read_text()
            .splitlines()
        )
        if row[2] in ("learned", "unchanged")
    }
    if len(roots) != 5 or baseline.keys() != {r.name for r in roots}:
        raise ValueError("Provide the five product roots in evaluation order")
    paths = [sorted(root.glob("train/good/*.png")) for root in roots]
    originals = [np.stack([read(p) for p in group[:96]]) for group in paths]
    banks = [bank(images) for images in originals]
    groups = [examples(Joint, images, seed) for images in banks]
    for j, root in enumerate(roots):
        valid = np.stack([read(p) for p in sorted(root.glob("validation/good/*.png"))])
        model = Comparison([g for i, g in enumerate(groups) if i != j], seed)
        model.challenge(root, seed, banks[j], valid)
        row = baseline[root.name]
        if row[2] == "unchanged":
            yield " ".join(row)
            continue
        if cache is None:
            sources = [b for i, b in enumerate(originals) if i != j]
            predict = live(
                Previous.learn(
                    sources, originals[j], valid, seed, extra=map(read, paths[j][96:])
                )
            )
        else:
            predict = cache(root, seed)
        yield from evaluate(
            root, seed, banks[j], model, predict, " ".join(row[3:]), modes=METHODS
        )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[2:])), int(sys.argv[1])):
        print(line, flush=True)
