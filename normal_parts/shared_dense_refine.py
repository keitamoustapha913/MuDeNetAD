"""Revalidate a discovered inventory at the resolution used to inspect each photo."""

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_dense_detail import segment, summary
from .shared_dense_objects import Proposal, detect, encode, layout, proposals
from .shared_dense_route import fit_shared
from .shared_dense_slots import grid, load_collections
from .shared_mobile_sites import amounts


class Contrast(torch.nn.Module):
    """Distance from an equally bright neutral patch in the learned representation."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, x):
        neutral = x.mean(-1, keepdim=True).expand_as(x)
        return (self.encoder(x) - self.encoder(neutral)).norm(dim=-1, keepdim=True)


def refine(net, images, n, count):
    features = np.concatenate(
        [
            encode(net, part.astype("f") / 127.5 - 1)
            for part in np.array_split(images, 1 + len(images) // 8)
        ]
    )
    eligible = [
        p
        for p in proposals(features, n)
        if p.count == count
        and p.matches >= 0.8 * n
        and p.valid >= 0.8 * (len(images) - n)
    ]
    return max(eligible, key=lambda p: p.matches + p.valid, default=None)


@dataclass
class Occupancy:
    """Learn limits from healthy images and apply them to individual photos."""

    net: torch.nn.Module | None
    proposal: Proposal
    ids: np.ndarray
    typical: np.ndarray
    low: float
    high: float

    @classmethod
    def learn(cls, net, healthy, n, count):
        p = refine(net, healthy, n, count)
        if p is None:
            return None
        masks = segment(net, p, healthy)
        result = layout(masks, n, count)
        if result is None:
            return None
        ids, ratios = result
        typical = np.median([amounts(m, ids) for m in masks[:n]], axis=0)
        return cls(net, p, ids, typical, float(ratios.min()), float(ratios.max()))

    def predict(self, images):
        masks = segment(self.net, self.proposal, images)
        ratios = np.stack([amounts(m, self.ids) for m in masks]) / self.typical
        return (ratios < self.low)[:, self.ids] | (
            (ratios > self.high)[:, self.ids] & masks
        )


def evaluate(root, train, models):
    paths = sorted(root.glob("train/good/*.png"))[: len(train)]
    valid = sorted(root.glob("validation/good/*.png"))
    test = sorted(root.glob("test/*/*.png"))
    healthy = [grid(read(p)) for p in valid]
    images = None
    for seed, model in models.items():
        proposal, _, similar = detect(train, healthy, len(healthy), model)
        if not similar:
            yield f"{root.name} {seed} coverage"
            continue
        if images is None:
            images = np.stack(
                [
                    cv.resize(im, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
                    for im in map(read, paths + valid + test)
                ]
            )
            shape = tuple(i * 2 for i in images.shape[1:3])
            labels = [p.parent.name for p in test]
            truth = [
                np.zeros(shape, bool)
                if l == "good"
                else load_mask(root, l, path, shape)
                for path, l in zip(test, labels, strict=True)
            ]
        held = len(train) + len(valid)
        options = []
        for name, net in [
            ("shared", model),
            ("contrast", Contrast(model)),
            ("chroma", None),
        ]:
            detector = Occupancy.learn(net, images[:held], len(train), proposal.count)
            if detector is None:
                yield f"{root.name} {seed} {name} rejected"
                continue
            p = detector.proposal
            yield f"{root.name} {seed} {name} count {p.count} train {p.matches} validation {p.valid}"
            pred = detector.predict(images[held:])
            options.append((p.matches + p.valid, name, pred))
            yield from summary(root, seed, name, pred, truth, labels)
        if options:
            _, choice, pred = max(options, key=lambda row: row[0])
            yield f"{root.name} {seed} selected {choice}"
            yield from summary(root, seed, "selected", pred, truth, labels)
        else:
            yield f"{root.name} {seed} coverage"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    cols = load_collections(roots)
    models = {s: fit_shared(cols, s) for s in (42, 7)}
    for root, train in zip(roots, cols, strict=True):
        for line in evaluate(root, train, models):
            print(line, flush=True)
