"""Fit on four collections, measure transfer to the fifth with frozen weights."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_atlas import (
    Atlas,
    affinity,
    clusters,
    divergence,
    index_map,
    patches,
    profiles,
    surprise,
    train,
)


def batch(paths):
    return torch.tensor(np.stack([patches(read(p)) for p in paths]))


def testset(root):
    xs = []
    ys = []
    groups = []
    for p in sorted((root / "test").glob("*/*.png")):
        g = p.parent.name
        im = read(p)
        if not xs:
            shape = im.shape[:2]
            grid = index_map(shape)
        if im.shape[:2] != shape:
            raise ValueError("Mixed image sizes")
        xs.append(patches(im))
        groups.append(g)
        if g == "good":
            ys.append(np.zeros(1024, int))
        else:
            mask = load_mask(root, g, p, shape)
            ys.append(np.bincount(grid[mask.astype(bool)], minlength=1024))
    return (
        torch.tensor(np.stack(xs)),
        np.stack(ys),
        np.array(groups),
        np.bincount(grid.ravel()),
    )


def ranking(z, truth, area):
    """Probability a random defective pixel outranks a normal one. Ties split evenly."""
    _, idx = np.unique(z, return_inverse=True)
    idx = idx.ravel()
    pos = np.bincount(idx, weights=truth)
    neg = np.bincount(idx, weights=area - truth)
    if not pos.sum() or not neg.sum():
        raise ValueError("Need both classes")
    return float(pos @ (neg.cumsum() - 0.5 * neg) / (pos.sum() * neg.sum()))


def dice(actual, hit, pred):
    return 200 * hit.sum() / max(1, actual.sum() + pred.sum())


def measure(model, valid, test, mode="mass"):
    ref = model.ref
    q = profiles(model.net, valid)
    same = affinity(q, ref)
    other = affinity(
        q, ref[torch.randperm(len(ref), generator=torch.Generator().manual_seed(2027))]
    )
    match = float(((same > other).float() + 0.5 * (same == other).float()).mean())
    x, y, g, area = test
    z = model.fields(x).numpy()
    flagged = model.masks(torch.from_numpy(z), mode).numpy()
    actual = y.sum(1)
    pred = flagged @ area
    hit = (flagged * y).sum(1)
    good = g == "good"
    out = [100 * match, int((ref.mean(0) > 0.01).sum())]
    for label in ("logical_anomalies", "structural_anomalies"):
        ids = g == label
        use = ids | good
        auc = np.mean(
            [
                ranking(a, b, area)
                for a, b in zip(z[ids], y[ids], strict=True)
                if b.sum() < area.sum()
            ]
        )
        out.extend([100 * auc, dice(actual[use], hit[use], pred[use])])
    out.extend(
        [dice(actual, hit, pred), int((pred[good] > 0).sum()), int((hit > 0).sum())]
    )
    return " ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in out)


def fold(banks, valid, test, j, seed):
    sources = [a for i, a in enumerate(banks) if i != j]
    net = train(sources, seed)
    for label, encoder, score in [
        ("cluster", clusters(sources, seed), divergence),
        ("shuffle", train(sources, seed, shuffle=True), divergence),
        ("ratio", net, surprise),
        ("atlas", net, divergence),
    ]:
        model = Atlas(encoder, banks[j], valid, score)
        for mode in ("strict", "peak", "mass") if label == "atlas" else ("mass",):
            yield label + "_" + mode, measure(model, valid, test, mode)


def run(roots, seed):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    banks = [batch(sorted((root / "train/good").glob("*.png"))[:96]) for root in roots]
    for j, root in enumerate(roots):
        valid = batch(sorted((root / "validation/good").glob("*.png")))
        test = testset(root)
        for label, values in fold(banks, valid, test, j, seed):
            yield f"{seed} {root.name} {label} {values}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, seed, *paths = sys.argv[1:]
    path = Path(f"shared_atlas_{int(seed)}.txt")
    lines = []
    for line in run(list(map(Path, paths)), int(seed)):
        print(line, flush=True)
        lines.append(line)
    result = "\n".join(lines) + "\n"
    if mode == "write":
        path.write_text(result)
    elif mode != "verify" or result != path.read_text():
        raise ValueError("Expected verify with matching results or write")
