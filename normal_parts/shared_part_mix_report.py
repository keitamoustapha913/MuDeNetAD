"""Audit whether healthy groups support more than one recurring identity."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import shared_occurrences as occ
from .data import read
from .shared_part_mix import Mix, patches, support
from .shared_pigment_report import recount


def run(roots):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    for root in roots:
        train = sorted((root / "train/good").glob("*.png"))[:96]
        valid = sorted((root / "validation/good").glob("*.png"))
        x = occ.gray(train)
        v = occ.gray(valid)
        _, w, n = occ.discover(x)
        k = w.shape[-1]
        paths = sorted((root / "test").glob("*/*.png"))
        for seed in [42, 7]:
            net = occ.train(x, w, n, seed)
            a, _ = occ.scan(x, net, k)
            b, _ = occ.scan(v, net, k)
            prefix = f"{root.name} {seed} {n}"
            if not occ.stable(a, b, n):
                yield f"{prefix} inactive"
                continue
            aa, pp = occ.fine(occ.gray(train, 2), net, k)
            _, vp = occ.fine(occ.gray(valid, 2), net, k)
            crops = patches(map(read, train), pp[:, :n].numpy(), k)
            val = patches(map(read, valid), vp[:, :n].numpy(), k)
            model = Mix.learn(crops, val, seed)
            control = Mix.learn(crops, val, seed, shuffle=True)
            for key, fit in [("real", model), ("shuffled", control)]:
                counts = ",".join(map(str, fit.expected.tolist()))
                yield f"{prefix} {key} {counts} {fit.agreement[0]} {fit.agreement[1]} {int(fit.reliable(len(train), len(valid)))}"
            if not model.reliable(len(train), len(valid)):
                continue
            region = support(x, pp[:, :n])
            cc, xy = occ.fine(occ.gray(paths, 2), net, k)
            rows = {}
            for path, s, pts in zip(paths, cc, xy, strict=True):
                image = read(path)
                masks = model.options(image, s, pts, k, aa, pp, region)
                g = path.parent.name
                truth = (
                    load_mask(root, g, path, image.shape[:2])
                    if g != "good"
                    else np.zeros(image.shape[:2], bool)
                )
                for key, mask in masks.items():
                    rows.setdefault(key, []).append(
                        (g, truth.sum(), (mask & truth).sum(), mask.sum())
                    )
            old = Path("shared_occurrences_localization.txt").read_text().splitlines()
            if f"{prefix} fine " + recount(rows["prior"]) not in old:
                raise ValueError("Baseline mismatch")
            for key, row in rows.items():
                avg = np.mean(
                    [
                        200 * h / (a + p)
                        for label, a, h, p in row
                        if label == "logical_anomalies"
                    ]
                )
                yield f"{prefix} {key} {recount(row)} {avg:.3f}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, *paths = sys.argv[1:]
    result = []
    for line in run(list(map(Path, paths))):
        print(line, flush=True)
        result.append(line)
    file = Path("shared_part_mix_results.txt")
    text = "\n".join(result) + "\n"
    if mode == "write":
        file.write_text(text)
    elif mode != "verify" or text != file.read_text():
        raise ValueError("Report mismatch")
