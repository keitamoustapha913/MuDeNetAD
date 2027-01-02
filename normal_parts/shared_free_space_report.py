"""Refit the free-space check and compare with a learned occupancy control."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from .data import read
from .shared_free_space import Review, gray
from .shared_pigment_report import recount
from .shared_texture_consistency_report import add


def features(g, ref):
    maps = [g.astype("f") / 128 - 1, (g.astype("f") - ref) / 64]
    for v in [g, ref]:
        f = v.astype("f")
        maps.append(abs(f - cv.GaussianBlur(f, (0, 0), 2)) / 20)
    return np.stack(
        [
            cv.resize(v, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA)
            for v in maps
        ]
    )


@torch.random.fork_rng(devices=[])
def fit(xs, ys, seed):
    torch.manual_seed(seed)
    x = torch.tensor(np.stack(xs))
    y = torch.tensor(np.stack(ys))
    net = nn.Sequential(
        nn.Conv2d(4, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(12, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.007)
    for _ in range(200):
        ids = torch.randint(len(x), (4,))
        d = [k for k in (1, 2) if torch.rand(()) > 0.5]
        z = net(x[ids].flip([k + 1 for k in d]))[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(z, y[ids].flip(d))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def control(train, review, seed):
    ims = list(map(gray, train))
    xs = [features(g, review.reference) for g in ims]
    ys = [
        cv.resize(
            review.occupied(g).astype("f"), x.shape[:0:-1], interpolation=cv.INTER_AREA
        )
        for g, x in zip(ims, xs, strict=True)
    ]
    return fit(xs, ys, seed)


def scores(group, label):
    return np.array([200 * h / (a + p) for kind, a, h, p in group if kind == label])


def report(root, seed, cache=None, save=None, *, others=()):
    train = [read(p) for p in sorted(root.glob("train/good/*.png"))[:96]]
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    review = Review.learn(train, valid, seed)
    if review is None:
        print(seed, root.name, "ineligible", flush=True)
        return
    net = control(train, review, seed)
    if cache is None:
        from .shared_split_pairs import Inspector

        sources = [
            np.stack([read(p) for p in sorted(r.glob("train/good/*.png"))[:96]])
            for r in others
        ]
        base = Inspector.learn(
            sources,
            np.stack(train),
            np.stack(valid),
            seed,
            extra=map(read, sorted(root.glob("train/good/*.png"))[96:]),
        )
    rows = {}
    changed = {}
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        key = str(path.relative_to(root))
        prior = (
            base.predict(image)
            if cache is None
            else np.unpackbits(cache[key], count=image.shape[0] * image.shape[1])
            .reshape(image.shape[:2])
            .astype(bool)
        )
        choices = review.options(image, prior)
        choices["network"] = prior
        if choices["frame"] is not prior:
            with torch.no_grad():
                logits = net(
                    torch.tensor(features(gray(image), review.reference))[None]
                )[0, 0].numpy()
            choices["network"] = choices["frame"] & (
                cv.resize(logits, prior.shape[::-1]) <= 0
            )
        if save is not None:
            save[key] = np.packbits(choices["joint"])
        label = path.parent.name
        truth = (
            np.zeros_like(prior, bool)
            if label == "good"
            else load_mask(root, label, path, image.shape[:2])
        )
        add(rows, label, truth, choices)
        for name, value in choices.items():
            changed[name] = changed.get(name, 0) + int(not np.array_equal(prior, value))
    for name, group in rows.items():
        logical = scores(group, "logical_anomalies")
        delta = logical - scores(rows["prior"], "logical_anomalies")
        structural = scores(group, "structural_anomalies")
        print(
            seed,
            root.name,
            name,
            recount(group),
            f"{structural.mean():.3f}",
            changed[name],
            f"{logical.mean():.3f}",
            (delta > 0).sum(),
            (delta < 0).sum(),
            flush=True,
        )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[2:]))
    if len(roots) != 5 or len(set(roots)) != 5:
        raise ValueError("Provide five distinct roots in evaluation order")
    for root in roots:
        report(root, int(sys.argv[1]), others=[r for r in roots if r != root])
