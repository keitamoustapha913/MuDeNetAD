"""Cross-product contour experiment on simulated validation and frozen proposals."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .cohort_outline import trace, unusual
from .cohort_results import ARCHIVE
from .cohort_results import read as load
from .contour_transfer import (
    component,
    features,
    fit,
    reconnect,
    response,
    samples,
    simulate,
    window,
)
from .contour_transfer_masks import path_for
from .data import read

OUTPUT = Path("normal_parts_contour_transfer.xz")
BRIDGE = Path("normal_parts_contour_bridge.xz")


def crops(root, split, seed):
    rng = np.random.default_rng(seed)
    for p in sorted(root.glob(split + "/good/*.png"))[::4]:
        image = read(p)
        for _ in range(2):
            y, x = rng.integers(0, np.array(image.shape[:2]) - 95)
            yield image[y : y + 96, x : x + 96]


def compare(im, mask, nets, outline=component):
    sl = window(mask)
    x = features(im[sl], mask[sl])
    yield mask
    yield trace(unusual(im, mask), mask)
    for net in nets:
        out = np.zeros_like(mask)
        if x is not None:
            out[sl] = outline(response(net, x), mask[sl])
        yield out
        yield cv.dilate(
            out.astype("B"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
        ).astype(bool)


def counts(masks, t):
    return [int(t.sum()), *[[int((m & t).sum()), int(m.sum())] for m in masks]]


def evaluate(root, folder, seed, data, nets, outline):
    rng = np.random.default_rng(202)
    val = []
    for j, crop in enumerate(crops(root, "validation", 99)):
        case = simulate(crop, rng, j % 2 == 0)
        if case is None:
            continue
        im, mask, t = case
        val.append(counts(compare(im, mask, nets, outline), t))
    test = {}
    for k, (area, _, prior) in data["images"].items():
        if prior is None:
            continue
        p = root / "test" / (k + ".png")
        im = read(p)
        with lzma.open(path_for(folder, root, seed, k), "rb") as f:
            mask = (
                np.unpackbits(
                    np.frombuffer(f.read(), np.uint8), count=im.shape[0] * im.shape[1]
                )
                .reshape(im.shape[:2])
                .astype(bool)
            )
        predictions = list(compare(im, mask, nets, outline))
        t = (
            load_mask(root, p.parent.name, p, mask.shape)
            if p.parent.name != "good"
            else np.zeros_like(mask)
        )
        row = counts(predictions, t)
        if row[:2] != [area, prior]:
            raise ValueError((root, k, row[:2], area, prior))
        test[k] = row
    return {"validation": val, "test": test}


def run(folder, roots, bridge=False):
    rows = {
        r.name: samples(crops(r, "train", 41 + i), 91 + i) for i, r in enumerate(roots)
    }
    archive = load(ARCHIVE)
    out = {}
    for seed in ("42", "7"):
        common = fit(np.concatenate(list(rows.values())), int(seed))
        out[seed] = {}
        for root in roots:
            name = root.name
            transfer = fit(
                np.concatenate([v for n, v in rows.items() if n != name]), int(seed)
            )
            record = evaluate(
                root,
                folder,
                seed,
                archive[seed]["second"][name],
                [common, transfer],
                reconnect if bridge else component,
            )
            out[seed][name] = record
            print(
                seed, name, len(record["validation"]), len(record["test"]), flush=True
            )
    with lzma.open(BRIDGE if bridge else OUTPUT, "wt") as f:
        json.dump(out, f)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    args = sys.argv[1:]
    bridge = args[0] == "--bridge"
    if bridge:
        args.pop(0)
    run(Path(args[0]), sorted(map(Path, args[1:])), bridge)
