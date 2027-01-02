"""Compare learned cross-section consistency with solidity on surplus objects."""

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
from .shared_site_completion import size
from .shared_site_growth_report import evaluate as previous
from .shared_site_shuffle import candidates, examples, fit, scores, select
from .shared_site_solidity import learn, unusual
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
    limits = learn(images + valid, cut)
    side = size([chroma(im) for im in images], cut)
    train = examples(images, cut, side)
    calibration = examples(valid, cut, side)
    models = {}
    for seed in (42, 7):
        model = fit(train, seed)
        thresholds = {k: float(v.max()) for k, v in scores(model, calibration).items()}
        paired = fit(train, seed, paired=True)
        pair_limit = float(scores(paired, calibration)["network"].max())
        models[seed] = model, thresholds, paired, pair_limit
        print(
            root.name,
            seed,
            "limits",
            side,
            len(train),
            len(calibration),
            *thresholds.values(),
            pair_limit,
            flush=True,
        )
    rows = {42: {}, 7: {}}
    different = {seed: [] for seed in rows}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        extra = unusual(im, cut, limits, n)
        candidate = candidates(im, cut, side, n)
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
            model, thresholds, paired, pair_limit = models[seed]
            masks = select(candidate, model, thresholds, extra.shape, n)
            masks["paired"] = select(
                candidate, paired, {"network": pair_limit}, extra.shape, n
            )["network"]
            outputs = {"direct": prior, "solidity": extra if extra.any() else prior}
            for name, mask in masks.items():
                outputs[name] = mask if mask.any() else prior
                outputs[name + "_add"] = mask | prior
            different[seed].append(
                [
                    not np.array_equal(outputs["network_count"], outputs[name])
                    for name in ("solidity", "direct", "network")
                ]
            )
            if collect is not None:
                collect(seed, path, outputs["network_count"])
            add(values, label, truth, outputs)
    for seed, pairs in different.items():
        print(root.name, seed, "differences", *np.sum(pairs, axis=0), flush=True)
    summarize(root, rows)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in sys.argv[1:]:
        evaluate(Path(root))
