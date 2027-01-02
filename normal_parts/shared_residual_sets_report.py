"""Measure missing residual material after compact part discovery."""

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
from .shared_residual_sets import Residual


def run(
    roots,
    extension=None,
    audit=None,
    review=None,
    combine=None,
    capture=None,
    compact_controls=False,
):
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
            if not model.reliable(len(train), len(valid)):
                continue
            region = support(x, pp[:, :n])
            if region is None:
                raise ValueError("No support for accepted inventory")
            rest = Residual.learn(
                map(read, train + valid),
                torch.cat([pp[:, :n], vp[:, :n]]).numpy(),
                region,
                k,
                len(train),
                seed,
            )
            if extension:
                study = extension(
                    rest,
                    map(read, train + valid),
                    torch.cat([pp[:, :n], vp[:, :n]]).numpy(),
                    len(train),
                    seed,
                )
                yield f"{prefix} {study.summary()}"
            if review:
                check = review(
                    rest,
                    list(map(read, train + valid)),
                    torch.cat([pp[:, :n], vp[:, :n]]).numpy(),
                    len(train),
                    seed,
                    float(aa[:, n - 1].min()),
                )
            cc, xy = occ.fine(occ.gray(paths, 2), net, k)
            rows = {}
            for path, s, pts in zip(paths, cc, xy, strict=True):
                image = read(path)
                compact = model.options(image, s, pts, k, aa, pp, region)
                prior = compact["complete"]
                masks = rest.options(image, pts[:n].numpy(), prior)
                if extension:
                    masks = study.options(image, pts[:n].numpy(), masks["complete"])
                if review:
                    reviewed = check.options(
                        image,
                        pts[:n].numpy(),
                        float(s[n - 1]),
                        masks["prior"],
                        masks["complete"],
                    )
                    masks = combine(masks, reviewed) if combine else reviewed
                if compact_controls:
                    masks = dict(masks, count=compact["prior"], mix=compact["complete"])
                if capture is not None:
                    capture(prefix, path, masks)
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
            old = (
                Path(
                    "shared_residual_sets_results.txt"
                    if extension
                    else "shared_part_mix_results.txt"
                )
                .read_text()
                .splitlines()
            )
            if not any(
                line.startswith(f"{prefix} complete " + recount(rows["prior"]) + " ")
                for line in old
            ):
                raise ValueError("Baseline mismatch")
            if audit is not None:
                audit(prefix, rows)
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
    file = Path("shared_residual_sets_results.txt")
    text = "\n".join(result) + "\n"
    if mode == "write":
        file.write_text(text)
    elif mode != "verify" or text != file.read_text():
        raise ValueError("Report mismatch")
