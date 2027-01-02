"""Compare shape-only evidence with surplus-gated localization."""

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_mobile_sites import chroma, discover
from .shared_pigment_report import recount
from .shared_site_growth_report import evaluate as previous
from .shared_site_solidity import learn, unusual
from .shared_texture_consistency_report import add


def evaluate(root, cache=None):
    images = [read(p) for p in sorted(root.glob("train/good/*.png"))[:96]]
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    if not images or not valid:
        raise ValueError("Missing healthy photos")
    cut, n, a, b, active = discover(
        [chroma(im) for im in images], [chroma(im) for im in valid]
    )
    eligible = active and a == len(images) and b == len(valid)
    print(root.name, n, a, b, int(eligible), flush=True)
    if not eligible:
        return
    if cache is None:
        cache = {}

        def save(seed, p, mask):
            cache[f"{seed}/{p.relative_to(root)}"] = np.packbits(mask)

        with redirect_stdout(io.StringIO()):
            previous(root, collect=save)
    limits = learn(images + valid, cut)
    print(root.name, "limits", *limits, flush=True)
    rows = {42: {}, 7: {}}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        extra = unusual(im, cut, limits, n)
        any_shape = unusual(im, cut, limits, n, False)
        label = path.parent.name
        truth = (
            load_mask(root, label, path, extra.shape)
            if label != "good"
            else np.zeros_like(extra)
        )
        for seed, values in rows.items():
            prior = (
                np.unpackbits(
                    cache[f"{seed}/{path.relative_to(root)}"], count=extra.size
                )
                .reshape(extra.shape)
                .astype(bool)
            )
            add(
                values,
                label,
                truth,
                {
                    "direct": prior,
                    "shape": any_shape if any_shape.any() else prior,
                    "add": prior | extra,
                    "surplus": extra if extra.any() else prior,
                },
            )
    summarize(root, rows)


def summarize(root, rows):
    for seed, values in rows.items():
        for name, group in values.items():
            damage = [
                (a, h, p) for label, a, h, p in group if label == "structural_anomalies"
            ]
            avg = np.mean([200 * h / (a + p) for a, h, p in damage])
            print(
                root.name,
                seed,
                name,
                recount(group),
                f"{avg:.3f}",
                int(sum(h for a, h, p in damage)),
                int(sum(p - h for a, h, p in damage)),
                flush=True,
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in sys.argv[1:]:
        evaluate(Path(root))
