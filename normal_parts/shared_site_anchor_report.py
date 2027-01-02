"""Measure surviving extension evidence on fragment orientation."""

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
from .shared_site_anchor import (
    exclude_body,
    fit,
    limits,
    narrow,
    proposals,
    samples,
    window,
)
from .shared_site_bends import features, scale
from .shared_site_completion import size
from .shared_site_contact import areas
from .shared_site_contact_report import evaluate as previous
from .shared_site_fragment import examples, fragment, train
from .shared_site_solidity_report import summarize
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

    side = size([chroma(im) for im in images], cut)

    bank = examples(images, cut, side)
    minimum = int(areas(images + valid, cut).min())

    region = window(bank)
    pairs = samples(images, cut, side, region)
    scaling = scale(pairs[:, :2])
    x = features(pairs, scaling)
    val = samples(valid, cut, side, region)[:, :2]
    calibration = features(val, scaling)
    clean = exclude_body(val, calibration, cut)
    models = {}
    for seed in (42, 7):
        net = fit(x[:, :2], seed)
        hard = fit(x, seed)
        local = fit(narrow(x), seed)
        thresholds = limits(net, hard, local, calibration, clean)
        models[seed] = (train(bank[:, :2], seed), net, hard, local, thresholds)
        print(root.name, seed, "limits", *thresholds.values(), flush=True)
    rows = {seed: {} for seed in models}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        shape = im.shape[:2]
        label = path.parent.name
        truth = (
            load_mask(root, label, path, shape)
            if label != "good"
            else np.zeros(shape, bool)
        )
        item = fragment(im, cut, n, minimum, side)
        for seed, model in models.items():
            prior = (
                np.unpackbits(
                    cache[f"{seed}/{path.relative_to(root)}"], count=truth.size
                )
                .reshape(shape)
                .astype(bool)
            )
            outputs = {"prior": prior}
            if item is not None:
                masks, info = proposals(im, item, bank, model, region, scaling, cut)
                outputs.update(masks)
                print(
                    root.name,
                    seed,
                    label,
                    path.stem,
                    truth.sum(),
                    *info,
                    *[(int(m.sum()), int((m & truth).sum())) for m in outputs.values()],
                    flush=True,
                )
            else:
                outputs.update(
                    dict.fromkeys(
                        (
                            "network",
                            "signal",
                            "signal_fit",
                            "learned",
                            "learned_fit",
                            "contrast",
                            "contrast_fit",
                            "angles",
                            "angles_fit",
                            "narrow",
                            "narrow_fit",
                            "clean",
                            "clean_fit",
                        ),
                        prior,
                    )
                )
            if collect is not None:
                collect(seed, path, outputs["angles"])
            add(rows[seed], label, truth, outputs)
    summarize(root, rows)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in sys.argv[1:]:
        evaluate(Path(root))
