"""Test predicted extension damage as an addition to the earlier shape detector."""

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_pigment_report import recount
from .shared_site_bends import features, patches, predictions, restore, scale, train
from .shared_site_completion import fit
from .shared_site_completion_report import dataset
from .shared_site_pose_report import evaluate as previous
from .shared_texture_consistency_report import add


def evaluate(root, cache=None, collect=None):
    group = dataset(root)
    if group is None:
        return
    data, cal, tests, _ = group
    paths = sorted(root.glob("test/*/*.png"))
    if cache is None:
        cache = {}

        def save(seed, path, mask):
            cache[f"{seed}/{path.relative_to(root)}"] = np.packbits(mask)

        with redirect_stdout(io.StringIO()):
            previous(root, group=group, collect=save)
    region = fit(data, 42)[1]
    train_paths = sorted(root.glob("train/good/*.png"))[:96]
    count = len(data) // len(train_paths)
    bank = np.concatenate(
        [
            patches(read(p), data[i * count : (i + 1) * count], region)
            for i, p in enumerate(train_paths)
        ]
    )
    valid = np.concatenate(
        [
            patches(read(p), items, region)
            for items, p in zip(
                cal, sorted(root.glob("validation/good/*.png")), strict=True
            )
        ]
    )
    scans = [
        patches(read(p), items, region) if items else None
        for p, (_, _, items) in zip(paths, tests, strict=True)
    ]
    limits = scale(bank)
    print(root.name, "window", *bank.shape[2:4], *limits[0], *limits[1], flush=True)
    for seed in (42, 7):
        rows = {}
        gray_scores = {}
        for mode in ("gray", "color"):

            def encode(v, gray=mode == "gray"):
                return features(v, limits, gray)

            net = train(encode(bank), seed)
            ref = predictions(encode(valid), net)[2]
            thresholds = {name: scores.max() for name, scores in ref.items()}
            if mode == "gray":
                gray_ref = ref
            else:
                for key in ("network", "both"):
                    thresholds["agree_" + key] = np.minimum(
                        gray_ref[key], ref[key]
                    ).max()
                    thresholds["strict_" + key] = 0.0
            for p, (label, truth, items), scan in zip(paths, tests, scans, strict=True):
                prior = (
                    np.unpackbits(
                        cache[f"{seed}/{p.relative_to(root)}"], count=truth.size
                    )
                    .reshape(truth.shape)
                    .astype(bool)
                )
                masks = {"previous": prior} if mode == "gray" else {}
                if items:
                    flips, out, scores = predictions(encode(scan), net)
                    if mode == "gray":
                        gray_scores[p] = scores
                    else:
                        for key in ("network", "both"):
                            gray = gray_scores[p][key]
                            scores["agree_" + key] = np.minimum(gray, scores[key])
                            scores["strict_" + key] = np.minimum(
                                gray - gray_ref[key].max(), scores[key] - ref[key].max()
                            )
                for name, threshold in thresholds.items():
                    extra = np.zeros_like(truth)
                    if items:
                        idx = scores[name].argmax()
                        if scores[name][idx] > threshold:
                            extra = restore(
                                out[idx],
                                flips[idx],
                                region,
                                items[idx][-1],
                                truth.shape,
                            )
                    masks[mode + "_" + name] = prior | extra
                if collect is not None and mode == "color":
                    collect(seed, p, masks["color_strict_network"])
                add(rows, label, truth, masks)
        for name, values in rows.items():
            avg = np.mean(
                [
                    200 * h / (a + p)
                    for label, a, h, p in values
                    if label == "structural_anomalies"
                ]
            )
            gained = [
                i
                for i, (before, after) in enumerate(
                    zip(rows["previous"], values, strict=True)
                )
                if before[0] == "structural_anomalies" and not before[2] and after[2]
            ]
            silent = sum(
                label == "structural_anomalies" and not h and not pred
                for label, _, h, pred in values
            )
            print(
                root.name,
                seed,
                name,
                recount(values),
                f"{avg:.3f}",
                len(gained),
                silent,
                flush=True,
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in sys.argv[1:]:
        evaluate(Path(root))
