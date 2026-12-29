"""Compare location ranking to the fixed baseline using the same boundary network."""

import argparse
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .site_chroma_field import ChromaField, fit_boundary
from .site_chroma_field_probe import trial
from .site_chroma_rank import RankReview
from .site_inventory_audit import SOURCES, load


def compare(root, *, wide=False, sizes=False, small=False, contrast=None):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    direct = ChromaField.learn(train, validation, 42, learned=False)
    if direct is None:
        print(root.name, "abstain", flush=True)
        return
    photos = [read(p) for p in sorted((root / "test/good").glob("*.png"))]
    runs = load(Path(__file__).resolve().parents[1] / SOURCES[root.name])
    for seed, rows in runs.items():
        boundary = fit_boundary(train, direct.mean, direct.scale, direct.core, seed)
        base = replace(direct, net=boundary)
        rank = RankReview.learn(
            base, train, validation, seed, wide=wide, small=small, contrast=contrast
        )
        if sizes:
            print(
                "weights",
                root.name,
                seed,
                rank.net.scales.softmax(0).detach().numpy()
                if contrast is None
                else contrast,
                flush=True,
            )
            control = RankReview.learn(base, train, validation, seed, wide=True)
            for radius in (6, 12, 24, 36):
                print(
                    "diameter",
                    root.name,
                    seed,
                    2 * radius,
                    trial([base, control, rank], photos, radius=radius)
                    .round(3)
                    .tolist(),
                    flush=True,
                )
            continue
        print(
            root.name,
            seed,
            rank.net.scales.softmax(0).detach().numpy()
            if contrast is None
            else contrast,
            rank.limit,
            flush=True,
        )
        for key, (a, _, pred) in rows.items():
            if pred:
                continue
            path = root / "test" / (key + ".png")
            im = read(path)
            mask = rank.predict(im, np.zeros(im.shape[:2], bool))
            if mask.any():
                hit = (
                    int(
                        (
                            mask & load_mask(root, path.parent.name, path, mask.shape)
                        ).sum()
                    )
                    if a
                    else 0
                )
                print(
                    "change", root.name, seed, key, int(mask.sum()), a, hit, flush=True
                )
        print(
            "transfer",
            root.name,
            seed,
            trial([base, rank], photos).round(3).tolist(),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    selection = parser.add_mutually_exclusive_group()
    parser.add_argument(
        "--sizes",
        action="store_true",
        help="Measure size sensitivity of all three methods",
    )
    selection.add_argument(
        "--wide",
        action="store_true",
        help="Replace ranking with the largest scale and uniform weights",
    )
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    selection.add_argument("--contrast", action="store_true", default=None)
    selection.add_argument(
        "--random", action="store_false", dest="contrast", default=None
    )
    selection.add_argument(
        "--small", action="store_true", help="Train on squares 8 to 20 pixels wide"
    )
    args = parser.parse_args()
    for root in args.roots:
        compare(
            root,
            wide=args.wide,
            sizes=args.sizes,
            small=args.small,
            contrast=args.contrast,
        )
