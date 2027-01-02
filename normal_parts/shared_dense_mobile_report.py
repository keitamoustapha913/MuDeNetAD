"""Relearn the mobile inventory from photos and compare against regional coverage."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import shared_occurrences as occ
from .data import read
from .shared_dense_detail import summary
from .shared_dense_mobile import classify, distances, train_editor, verify
from .shared_dense_route import background
from .shared_dense_slots import fit, grid, load_collections, partition
from .shared_free_space import Review
from .shared_part_mix import Mix, encode, patches


def masks(images, base, mix, review, k, points, prob, pred):
    n = len(mix.expected)
    for im, prior, xy, types, kind in zip(
        images, base, points, prob, pred, strict=True
    ):
        if kind in (1, 3):
            yield review.options(im, review.area)["joint"]
        elif kind == 2:
            yield mix.surplus(prior.shape, types[: n + 1].argmax(1), xy[: n + 1], k)
        else:
            yield prior


def evaluate(root, cols, train, review_raw=None, seeds=(42, 7), extension=None):
    paths = sorted(root.glob("train/good/*.png"))[: len(train)]
    valid = sorted(root.glob("validation/good/*.png"))
    nt = len(paths)
    held = nt + len(valid)
    x, v = occ.gray(paths), occ.gray(valid)
    _, w, n = occ.discover(x)
    k = w.shape[-1]
    for seed in seeds:
        name = f"{root.name} {seed}"
        net = occ.train(x, w, n, seed)
        a, _ = occ.scan(x, net, k)
        b, _ = occ.scan(v, net, k)
        if not occ.stable(a, b, n):
            yield f"{name} count {n} unstable"
            continue
        if n + 2 > a.shape[1]:
            yield f"{name} count {n} insufficient ranks"
            continue
        scores, points = occ.fine(occ.gray(paths + valid, 2), net, k)
        healthy = list(map(read, paths + valid))
        crops = patches(healthy, points[:, : n + 2].numpy(), k)
        mix = Mix.learn(crops[:nt, :n], crops[nt:, :n], seed)
        yield f"{name} inventory {mix.expected.tolist()} agreement {mix.agreement}"
        if not mix.reliable(nt, len(valid)):
            continue
        review = Review.learn(healthy[:nt], healthy[nt:], seed)
        if review is None:
            yield f"{name} no enclosure"
            continue
        test = sorted(root.glob("test/*/*.png"))
        images = list(map(read, test))
        s, xy = occ.fine(occ.gray(test, 2), net, k)
        samples = encode(
            np.concatenate((crops, patches(images, xy[:, : n + 2].numpy(), k)))
        )
        types = mix.net(samples).detach()
        evidence = torch.stack(
            (torch.cat((scores, s))[:, : n + 2], distances(samples, nt)), -1
        )
        model = train_editor(evidence[:nt], types[:nt], seed)
        raw = classify(model, evidence, types, nt)
        checked = verify(raw, evidence, types, nt, held)
        labels = [p.parent.name for p in test]
        shape = images[0].shape[:2]
        truth = [
            np.zeros(shape, bool) if l == "good" else load_mask(root, l, p, shape)
            for p, l in zip(test, labels, strict=True)
        ]
        groups = partition(fit(cols, seed), train)
        coarse = background(
            groups, train, list(map(grid, healthy[nt:] + images)), len(valid), seed
        )[len(valid) :]
        base = [
            cv.resize(m.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST) > 0
            for m in coarse
        ]
        yield from summary(root, seed, "coverage", base, truth, labels)
        for label, pred in [
            ("raw", raw),
            ("count", torch.where(checked == 3, 0, checked)),
            ("verified", checked),
        ]:
            yield f"{name} {label} validation alarms {int((pred[nt:held] != 0).sum())} test decisions {pred[held:].bincount(minlength=4).tolist()}"
            results = list(
                masks(images, base, mix, review, k, xy, types[held:], pred[held:])
            )
            yield from summary(root, seed, label, results, truth, labels)
            if label == "raw" and review_raw is not None:
                variants = review_raw(
                    images,
                    healthy,
                    points,
                    nt,
                    k,
                    n,
                    seed,
                    review.area,
                    raw[held:],
                    xy,
                    types[held:],
                    mix.confidence,
                )
                for mode, limit, changes in variants:
                    refined = results.copy()
                    for i, local in changes.items():
                        refined[i] = base[i] | local
                    yield f"{name} {mode} limit {limit:.4f} replaced {sorted(changes)}"
                    yield from summary(root, seed, mode, refined, truth, labels)
                    if extension is not None and mode == "positive":
                        for variant, updated in extension(
                            healthy, images, points, nt, k, n, seed, review, xy, refined
                        ):
                            label, details = variant.split(" ", 1)
                            yield f"{name} {label} {details}"
                            yield from summary(
                                root, seed, label, updated, truth, labels
                            )
                break


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    cols = load_collections(roots)
    for root, train in zip(roots, cols, strict=True):
        for line in evaluate(root, cols, train):
            print(line, flush=True)
