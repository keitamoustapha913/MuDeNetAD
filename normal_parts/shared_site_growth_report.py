"""Measure growth and mask replacement against the same palette alarms."""

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_field_regions import resize
from .shared_mobile_sites import chroma, discover
from .shared_pigment import colors
from .shared_pigment_report import recount
from .shared_site_bends_report import evaluate as previous
from .shared_site_growth import border_fraction, combine, expand, learn, learn_border
from .shared_site_material import outline, peak, reference
from .shared_texture_consistency_report import add


def evaluate(root, cache=None, collect=None):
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
    lookup, bg = reference(images[:32])
    stats = learn(images, cut, bg)

    radius, cutoff = learn_border(images, cut, stats[0])
    print(root.name, "border", stats[0], radius, round(cutoff, 5), flush=True)

    def score(im):
        return np.log1p(lookup[0, colors(im)])

    limit = max(peak(score(im)) for im in valid)
    rows = {42: {}, 7: {}}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        material = outline(score(im), limit)
        grown = expand(im, bg, material, cut, stats)
        isolated = (
            material.any()
            and border_fraction(
                resize(chroma(im) > cut, material.shape), material, radius
            )
            <= cutoff
        )
        direct = (
            expand(im, bg, material, cut, stats, bridge=False) if isolated else material
        )
        label = path.parent.name
        truth = (
            load_mask(root, label, path, material.shape)
            if label != "good"
            else np.zeros_like(material)
        )
        for seed, values in rows.items():
            prior = (
                np.unpackbits(
                    cache[f"{seed}/{path.relative_to(root)}"], count=material.size
                )
                .reshape(material.shape)
                .astype(bool)
            )
            outputs = {
                "add": prior | material,
                "first": material if material.any() else prior,
                "growth_add": prior | grown,
                "growth_first": grown if material.any() else prior,
                "select": combine(prior, material, material, stats[0]),
                "select_grown": combine(prior, material, grown, stats[0]),
            }
            outputs["border"] = grown if isolated else prior | material
            outputs["border_seed"] = material if isolated else prior | material
            outputs["border_add"] = prior | (grown if isolated else material)
            outputs["direct"] = direct if isolated else prior | material
            # Bridge only if the seed covers less than half a typical body.
            outputs["sparse"] = (
                outputs["border"]
                if material.sum() < stats[0] / 2
                else outputs["direct"]
            )
            if collect is not None:
                collect(seed, path, outputs["direct"])
            add(values, label, truth, outputs)
    for seed, values in rows.items():
        for name, group in values.items():
            avg = np.mean(
                [
                    200 * h / (a + p)
                    for label, a, h, p in group
                    if label == "structural_anomalies"
                ]
            )
            gained = lost = tp = fp = 0
            for old, new in zip(values["add"], group, strict=True):
                if old[0] == "structural_anomalies":
                    gained += int(not old[2] and new[2] > 0)
                    lost += int(old[2] > 0 and not new[2])
                    tp += int(new[2])
                    fp += int(new[3] - new[2])
            print(
                root.name,
                seed,
                name,
                recount(group),
                f"{avg:.3f}",
                gained,
                lost,
                tp,
                fp,
                flush=True,
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in sys.argv[1:]:
        evaluate(Path(root))
