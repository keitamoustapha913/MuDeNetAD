"""Learn within-image color differences at recurring compact parts."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import shared_occurrences as occ
from .data import read
from .shared_dense_archive import write_masks
from .shared_dense_color_context import SIDE, calibrate, preserve_shapes, review, train
from .shared_dense_silhouette_report import report
from .shared_palette_refine_report import load_prior, unpack


def colors(image, points, side=2 * SIDE):
    b, g, r = cv.split(image.astype("f"))
    x, y = np.rint(points).astype(int).T
    return cv.blur(np.stack([b - r, g - (b + r) / 2], -1), (side, side))[y, x]


def spread(values):
    return float(np.linalg.norm(values[:, None] - values[None, :], axis=-1).max())


def references(training, valid, seed):
    low = occ.gray(training)
    _, templates, n = occ.discover(low)
    net = occ.train(low, templates, n, seed)
    paths = training + valid
    _, points = occ.fine(occ.gray(paths, 2), net, templates.shape[-1])
    scale = np.array(read(training[0]).shape[1::-1]) / [128, 96]
    centers = (points[:, :n].numpy()[:, :, ::-1] + 0.5) * scale - 0.5
    values = np.stack(
        [colors(read(p), xy) for p, xy in zip(paths, centers, strict=True)]
    )
    return np.median(values[: len(training)], axis=(0, 1)), max(map(spread, values)), n


def compare(path, old, center, limit):
    if old.sum() < 2 * SIDE**2:
        return old
    _, lab, stats, pts = cv.connectedComponentsWithStats(old.astype("B"))
    ids = np.flatnonzero(stats[1:, 4] >= SIDE**2) + 1
    if len(ids) != 2:
        return old
    pair = colors(read(path), pts[ids])
    if spread(pair) <= limit:
        return old
    # Retain fragments outside the pair. Discard only the member that looks more typical.
    distance = np.linalg.norm(pair - center, axis=1)
    if distance[0] == distance[1]:
        return old
    return old & (lab != ids[distance.argmin()])


def evaluate(root, archives, save_to=None):
    training = sorted(root.glob("train/good/*.png"))[:96]
    valid = sorted(root.glob("validation/good/*.png"))
    test = sorted(root.glob("test/*/*.png"))
    shape = read(training[0]).shape[:2]
    for seed, source in archives:
        archive = load_prior(source)
        prior = [
            unpack(archive[root.name, seed, p.relative_to(root).as_posix()], shape)
            for p in test
        ]
        center, limit, n = references(training, valid, seed)
        yield f"{root.name} {seed} count {n} spread {limit:.5f} median {center[0]:.5f} {center[1]:.5f}"
        net = train(map(read, training), seed)
        threshold = calibrate(map(read, valid), net)
        outputs = {"prior": prior, "shape": [], "pair": [], "joint": []}
        for path, old in zip(test, prior, strict=True):
            _, nearby = review(path, old, net, threshold)
            refined = preserve_shapes(old, nearby)
            pair = compare(path, old, center, limit)
            outputs["shape"].append(refined)
            outputs["pair"].append(pair)
            outputs["joint"].append(
                pair if refined is old else compare(path, refined, center, limit)
            )
        if save_to is not None:
            with lzma.open(
                save_to / f"shared_dense_color_pairs_{seed}.txt.xz", "xt"
            ) as stream:
                write_masks(root, seed, outputs["joint"], stream)
        for key in ("shape", "pair", "joint"):
            changed = [
                str(p.relative_to(root))
                for p, a, b in zip(test, prior, outputs[key], strict=True)
                if not np.array_equal(a, b)
            ]
            yield f"{root.name} {seed} {key} changed {changed}"
        yield from report(root, seed, test, outputs)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    args = sys.argv[2:]
    save_to = None
    if args[:1] == ["--save-to"]:
        save_to = Path(args[1])
        args = args[2:]
    archives = [
        (int(seed), path) for seed, path in zip(args[::2], args[1::2], strict=True)
    ]
    for line in evaluate(Path(sys.argv[1]), archives, save_to):
        print(line, flush=True)
