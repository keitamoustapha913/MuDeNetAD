"""Compare remaining material checks on the same automatically discovered sets."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_mobile_remainder import Remainder, profiles
from .shared_mobile_templates import Search, Space, discover, split, train
from .shared_mobile_templates_report import gray
from .shared_pigment_report import recount
from .shared_texture_consistency_report import add


def compare(search, images, n, m, seeds):
    k = search.count
    p, x = search.observe(images)
    space = Space.learn(search, images[:n], p[:n])
    stop = n + m
    bank = np.stack(
        [profiles(im, row[:k], space) for im, row in zip(images, p, strict=True)]
    )
    alarms = {}
    for mode in ("single", "equal", "learned"):
        model = Remainder.fit(space, k, bank[:n], bank[n:stop], mode)
        if model is not None:
            scores = model.scores(bank)
            alarms[mode] = scores < model.minimum
            yield (
                f"{mode} {len(model.indices)} {scores[:n].std():.6f} {model.minimum:.6f}",
                None,
            )
    for seed in seeds:
        logits = train(x[:n], k, seed)(x)
        expected = split(logits[:n], k)
        if expected != split(logits[n:stop], k):
            expected = None
        active = (logits[..., 0].numpy() > 0) & (p[:, :, 2] >= 0)
        types = logits[..., 1].numpy() > 0
        ok = active.sum(1) == k
        if expected is not None:
            ok &= (active & types).sum(1) == expected
        if ok[n:stop].mean() < 0.9:
            yield f"{seed} inactive", None
            continue
        masks = []
        for i in range(stop, len(images)):
            region = space.available(images[i], p[i, active[i]])
            prior = search.outline(region, p[i], active[i], types[i], expected)
            options = {"prior": prior}
            for mode, missing in alarms.items():
                options[mode] = region if missing[i] and not prior.any() else prior
            if "learned" in options:
                # A guard control rejects weak extra candidates or uncertain substitutions.
                weak = False
                if active[i].sum() > k:
                    weak = logits[i, active[i], 0].min() < 1
                elif active[i].sum() == k and expected is not None:
                    weak = logits[i, active[i], 1].abs().min() < 1
                options["guard"] = options["learned"]
                if weak:
                    options["guard"] = (
                        region if alarms["learned"][i] else np.zeros_like(region)
                    )
            masks.append(options)
        yield str(seed), masks


def summarize(rows):
    for name, data in rows.items():
        logical = [
            2 * hit / (actual + pred)
            for label, actual, hit, pred in data
            if label == "logical_anomalies"
        ]
        yield f"{name} {recount(data)} {100 * np.mean(logical):.3f}"


def run(root):
    paths = sorted(root.glob("train/good/*.png"))
    images = [gray(p) for p in paths[:40]]
    proposal = discover(images)
    if proposal is None:
        yield f"{root.name} inactive"
        return
    valid = sorted(root.glob("validation/good/*.png"))
    test = sorted(root.glob("test/*/*.png"))
    images.extend(gray(p) for p in paths[40:] + valid + test)
    for title, masks in compare(
        Search(*proposal), images, len(paths), len(valid), (42, 7)
    ):
        if masks is None:
            yield f"{root.name} {title}"
            continue
        rows = {}
        for path, options in zip(test, masks, strict=True):
            shape = read(path).shape[:2]
            label = path.parent.name
            truth = (
                np.zeros(shape, bool)
                if label == "good"
                else load_mask(root, label, path, shape)
            )
            add(
                rows,
                label,
                truth,
                {
                    key: cv.resize(
                        v.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST
                    )
                    > 0
                    for key, v in options.items()
                },
            )
        for row in summarize(rows):
            yield f"{root.name} {title} {row}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        for line in run(root):
            print(line, flush=True)
