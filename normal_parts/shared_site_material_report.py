"""Compare unusual material outlines with earlier site and bend predictions."""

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
from .shared_site_bends_report import evaluate as previous
from .shared_site_material import outline, peak, reference, scores, train
from .shared_texture_consistency_report import add


def evaluate(root, cache=None):
    images = [read(p) for p in sorted(root.glob("train/good/*.png"))[:96]]
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    if not images or not valid:
        raise ValueError("Missing healthy examples")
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
    ref = reference(images[:32])
    for seed in (42, 7):
        net = train(images[32:], ref, cut, seed)
        limits = {"palette": 0.0, "learned": 0.0}
        for im in valid:
            for name, value in scores(im, ref, net).items():
                limits[name] = max(limits[name], peak(value))
        print(
            root.name,
            seed,
            "limits",
            *(round(v, 5) for v in limits.values()),
            flush=True,
        )
        rows = {}
        for p in sorted(root.glob("test/*/*.png")):
            im = read(p)
            prior = (
                np.unpackbits(
                    cache[f"{seed}/{p.relative_to(root)}"],
                    count=im.shape[0] * im.shape[1],
                )
                .reshape(im.shape[:2])
                .astype(bool)
            )
            masks = {"previous": prior}
            for name, x in scores(im, ref, net).items():
                extra = outline(x, limits[name])
                masks[name] = extra
                masks[name + "_add"] = prior | extra
                masks[name + "_first"] = extra if extra.any() else prior
            label = p.parent.name
            truth = (
                load_mask(root, label, p, prior.shape)
                if label != "good"
                else np.zeros_like(prior)
            )
            add(rows, label, truth, masks)
        for name, group in rows.items():
            avg = np.mean(
                [
                    200 * h / (a + p)
                    for label, a, h, p in group
                    if label == "structural_anomalies"
                ]
            )
            gained = lost = 0
            for old, new in zip(rows["previous"], group, strict=True):
                if old[0] == "structural_anomalies":
                    gained += int(not old[2] and new[2] > 0)
                    lost += int(old[2] > 0 and not new[2])
            print(
                root.name,
                seed,
                name,
                recount(group),
                f"{avg:.3f}",
                gained,
                lost,
                flush=True,
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in sys.argv[1:]:
        evaluate(Path(root))
