"""Recheck applicability of learned mobile inventories using only healthy views."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import shared_occurrences as occ
from .data import read
from .shared_outline_cache import key
from .shared_part_mix import Mix, patches
from .shared_silhouette_completion import Outline, gray, threshold
from .shared_texture_consistency import strongest, support, surface


def eligible(train, valid):
    x, v = occ.gray(train), occ.gray(valid)
    _, w, n = occ.discover(x)
    k = w.shape[-1]
    for seed in [42, 7]:
        net = occ.train(x, w, n, seed)
        a, _ = occ.scan(x, net, k)
        b, _ = occ.scan(v, net, k)
        limit = occ.count(a, n)
        matches = [int(((s > limit).sum(1) == n).sum()) for s in (a, b)]
        info = [n, *matches]
        accepted = False
        if occ.stable(a, b, n):

            def crops(paths, net=net):
                _, points = occ.fine(occ.gray(paths, 2), net, k)
                return patches(map(read, paths), points[:, :n].numpy(), k)

            mix = Mix.learn(crops(train), crops(valid), seed)
            info.extend(mix.agreement)
            accepted = mix.reliable(len(train), len(valid))
        yield seed, info, accepted


def texture(sample, area, peak):
    strength, local, mean, _ = sample
    return strongest((local < peak) * (mean > 35) * area * (strength - 3).clip(0, 5))


def rebuild(root, ready, cache, folder):
    train = sorted(root.glob("train/good/*.png"))[:96]
    valid = sorted(root.glob("validation/good/*.png"))
    images = [read(p) for p in train + valid]
    grays = [gray(im) for im in images]
    cut = threshold(grays[: len(train)])
    if cut is None:
        raise ValueError("Missing prior silhouette model")
    outline = Outline(grays[: len(train)], cut, 42)
    outline.calibrate(grays)
    samples = np.stack([surface(im) for im in images])
    area = support(samples[: len(train)])
    peak = np.percentile(samples[: len(train), 3], 97)
    limit = max(texture(a, area, peak)[0] for a in samples)
    saved = {}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        score, mask = texture(surface(im), area, peak)
        extra = (
            cv.resize(mask.astype("B"), im.shape[1::-1], interpolation=cv.INTER_NEAREST)
            > 0
        )
        for seed in ready:
            name = key(f"{root.name} {seed}", path)
            prior = (
                np.unpackbits(cache[name], count=im.shape[0] * im.shape[1]).reshape(
                    im.shape[:2]
                )
                > 0
            )
            base = outline.options(gray(im), prior)["linear_margin"]
            if not base.any() and score > limit:
                base = extra
            saved[name] = np.packbits(base)
    np.savez_compressed(folder / f"{root.name}.npz", **saved)


def run(root, cache, folder):
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    train = sorted(root.glob("train/good/*.png"))[:96]
    valid = sorted(root.glob("validation/good/*.png"))
    ready = []
    rows = []
    for seed, info, active in eligible(train, valid):
        if active:
            ready.append(seed)
        rows.append(" ".join(map(str, [root.name, seed, int(active), *info])))
    if ready:
        with np.load(cache) as data:
            rebuild(root, ready, data, folder)
    return rows


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    from itertools import repeat

    cache, folder, *roots = map(Path, sys.argv[1:])
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    folder.mkdir(exist_ok=True, parents=True)
    lines = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for report in pool.map(run, roots, repeat(cache), repeat(folder)):
            print(*report, sep="\n", flush=True)
            lines.extend(report)
    (folder / "selection.txt").write_text("\n".join(lines) + "\n")
