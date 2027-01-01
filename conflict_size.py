"""Remove the area preference while keeping the two learned checks fixed."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from local_outline import LocalOutline
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.warning_cache import score, unpack
from patch_context_audit import accept


def check(archive, roots):
    with lzma.open(archive, "rb") as stream:
        product, seed, keys = json.loads(stream.readline())
        root = next(r for r in roots if r.name == product)
        run = dict(
            map(json.loads, Path("patch_context_results.txt").read_text().splitlines())
        )[product]
        scores = run["scores"]
        approved = accept(scores["42_1"], 0.95) & accept(scores["7_1"], 0.95)
        proposals = dict(
            map(json.loads, Path("local_outline_results.txt").read_text().splitlines())
        )[product]["rows"]
        prior = {
            k: list(map(int, (n, h, a)))
            for p, k, n, _, _, h, a in map(
                str.split, Path(f"paired_fresh_{seed}.txt").read_text().splitlines()
            )
            if p == product
        }
        if (
            set(keys) != set(prior)
            or len(keys) != len(prior)
            or set(proposals) != set(prior)
            or not approved <= prior.keys()
        ):
            raise ValueError("Photo list mismatch")
        keep = {k for k in approved if prior[k][2] > 0}

        def images(split):
            return (
                read(path) for path in sorted((root / split / "good").glob("*.png"))
            )

        detector = LocalOutline(images("train"), images("validation")) if keep else None
        shape = next(images("train")).shape[:2]
        size = (shape[0] * shape[1] + 7) // 8
        conflicts = {}
        for key in keys:
            blob = stream.read(size)
            if len(blob) != size:
                raise ValueError("Incomplete archive")
            if key not in keep:
                continue
            path = root / "test" / (key + ".png")
            image = read(path)
            mask = unpack(blob, shape)
            alternative = detector.predict(image)
            if image.shape[:2] != shape or int(alternative.sum()) != run["areas"][key]:
                raise ValueError("Changed image or alternative")
            disjoint = not (mask & alternative).any()
            truth = load_mask(root, path.parent.name, path, shape)
            if (
                score(mask, truth) != prior[key]
                or score(alternative, truth) != proposals[key]
            ):
                raise ValueError("Different score")
            if disjoint:
                conflicts[key] = proposals[key]
        if stream.read(1):
            raise ValueError("Trailing masks")
    return [product, seed, len(prior), len(keep), conflicts]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:6]))
    for archive in map(Path, sys.argv[6:]):
        print(json.dumps(check(archive, roots), allow_nan=False), flush=True)
