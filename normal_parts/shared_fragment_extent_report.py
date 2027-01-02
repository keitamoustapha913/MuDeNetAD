"""Measure cross-product outline selection with and without a simulated hint."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_fragment_extent import (
    Previous,
    Ranker,
    bank,
    example,
    examples,
    records,
    resize,
)
from .shared_pigment_report import recount
from .shared_texture_consistency_report import add


def challenge(root, seed, images, model, valid):
    for irregular in (False, True):
        rng = np.random.default_rng(seed + 100)
        rows = []
        for image in valid:
            x, y = records(*example(images, rng, resize(image), irregular=irregular))
            rows.append([y[0], y[model.fixed], y[model.choose(x)], max(y)])
        kind = "shifted" if irregular else "tinted"
        print(
            seed,
            root.name,
            kind,
            model.fixed,
            len(rows),
            *[f"{v:.3f}" for v in np.mean(rows, 0) * 100],
            file=sys.stderr,
            flush=True,
        )


def evaluate(
    root, seed, images, model, predict, expected, *, modes=("prior", "fixed", "learned")
):
    rows = {}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        earlier, warning = predict(path, im)
        if earlier.any():
            if not np.array_equal(earlier, warning):
                raise ValueError("Previous check modified a nonempty prediction")
            results = dict.fromkeys(modes, warning)
        else:
            results = model.options(im, images, warning)
        label = path.parent.name
        truth = (
            np.zeros_like(warning)
            if label == "good"
            else load_mask(root, label, path, im.shape[:2])
        )
        add(rows, label, truth, results)
    for name, row in rows.items():
        avg = np.mean(
            [
                200 * h / (a + p)
                for label, a, h, p in row
                if label == "structural_anomalies"
            ]
        )
        result = f"{recount(row)} {avg:.3f}"
        if name == "prior" and result != expected:
            raise ValueError((root.name, result, expected))
        yield f"{seed} {root.name} {name} {result}"


def live(previous):
    def predict(_, image):
        prior = previous.base.predict(image)
        return prior, previous.review.options(image, prior)["shuffle"]

    return predict


def run(roots, seed, cache=None):
    baseline = {
        row[1]: row
        for row in (
            line.split()
            for line in Path(f"shared_chroma_context_{seed}.txt")
            .read_text()
            .splitlines()
        )
        if row[2] in ("shuffle", "unchanged")
    }
    if len(roots) != 5 or baseline.keys() != {r.name for r in roots}:
        raise ValueError("Provide the five product roots in evaluation order")
    paths = [sorted(root.glob("train/good/*.png")) for root in roots]
    originals = [np.stack([read(p) for p in group[:96]]) for group in paths]
    banks = [bank(images) for images in originals]
    groups = [examples(images, seed) for images in banks]
    for j, root in enumerate(roots):
        valid = np.stack([read(p) for p in sorted(root.glob("validation/good/*.png"))])
        model = Ranker.learn([g for i, g in enumerate(groups) if i != j], seed)
        challenge(root, seed, banks[j], model, valid)
        row = baseline[root.name]
        if row[2] == "unchanged":
            # No warning was added at this stage, so there is no outline to extend.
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
        yield from evaluate(root, seed, banks[j], model, predict, " ".join(row[3:]))


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[2:])), int(sys.argv[1])):
        print(line, flush=True)
