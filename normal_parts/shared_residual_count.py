"""Learn candidate counts and surface appearance after compact part discovery."""

from collections import Counter

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import shared_residual_lengths as length
from .shared_residual_overlap import Overlap


def spectrum(g, detection, lengths, offset=0):
    """Align the full-resolution image and measure variation along the major axis."""
    _, group, c, a, _ = detection
    sy, sx = np.array(g.shape) / [110, 160]
    center = (c + 0.5) * [sx, sy] - 0.5
    scale = (sx + sy) / 2
    w = int(lengths[group] * scale)
    h = max(4, round(8 * scale))
    matrix = cv.getRotationMatrix2D(tuple(center), a, 1)
    matrix[:, 2] += np.array([w / 2, h / 2 + offset * h]) - center
    region = cv.warpAffine(g, matrix, (w, h)).astype("f") / 255
    return np.concatenate(
        [
            np.abs(np.fft.rfft(np.diff(z, axis=1), n=256, axis=1)).mean(0)
            for z in [region[h // 4 : 3 * h // 4], region]
        ]
    ).astype("f")


def normalize(x):
    return x / x.amax(1, keepdim=True).clamp_min(0.01)


@torch.random.fork_rng(devices=[])
def train(pos, neg, seed, steps=150):
    torch.manual_seed(seed)
    x = normalize(torch.tensor(np.stack(pos + neg)))
    mu = x.mean(0)
    y = (torch.arange(len(x)) < len(pos)).float()
    net = nn.Sequential(nn.Linear(x.shape[1], 16), nn.SiLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(steps):
        p = net(x - mu + torch.randn_like(x) * 0.1).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(p, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), mu


def bands(positive):
    peaks = np.array([v[:129].argmax() for v in positive])
    return (np.abs(peaks[:, None] - np.arange(129)) <= 2).mean(0) > 0.1


def mode(rows):
    return Counter(rows).most_common(1)[0][0]


def draw(shape, detections, lengths, labels, expected=None):
    mask = np.zeros(shape, "B")
    counts = np.bincount(labels, minlength=len(lengths))
    for (_, _, center, angle, _), label in zip(detections, labels, strict=True):
        if expected is not None and counts[label] <= expected[label]:
            continue
        box = cv.boxPoints((tuple(center), (float(lengths[label]), 6.0), float(angle)))
        cv.fillConvexPoly(
            mask,
            ((box + 0.5) * [shape[1] / 160, shape[0] / 110]).round().astype("i"),
            1,
        )
    return mask > 0


def assign(prob, expected):
    """Retain the expected inventory before assigning surplus binary identities."""
    n = len(prob)
    long_count = int(np.clip((prob > 0.5).sum(), expected[1], n - expected[0]))
    result = np.zeros(n, dtype=int)
    result[np.argsort(-prob, kind="stable")[:long_count]] = 1
    return result


class Inventory(Overlap):
    methods = (
        "prior",
        "separate",
        "raw",
        "peak",
        "neural",
        "all",
        "template",
        "complete",
    )

    def __init__(self, rest, images, centers, n, seed):
        self.rest = rest
        self.nets = {}
        self.active = False
        images = list(images)
        samples = [
            length.observe(rest, im, c) for im, c in zip(images, centers, strict=True)
        ]
        self.ts = length.templates(list(length.isolated(samples[:n])))
        if not self.ts:
            return
        self.lengths = [v.shape[1] - 8 for v in self.ts]
        proposals = [length.scan(im, z, self.ts, None) for im, z, _ in samples]
        self.reference_candidates = proposals
        self.count = mode([len(d) for d in proposals[:n]])
        # Previous two-length review is an independent baseline.
        self.learn_pairs(
            [
                length.describe(s, d[:2])
                for s, d in zip(samples, proposals, strict=True)
            ],
            n,
            seed,
        )
        if not self.nets or not self.count:
            return
        gray = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in images]
        rows = [
            [spectrum(g, d, self.lengths) for d in ds]
            for g, ds in zip(gray, proposals, strict=True)
        ]
        positive = [v for row in rows[:n] for v in row[: self.count]]
        negative = [
            spectrum(g, d, self.lengths, offset)
            for g, ds in zip(gray[:n], proposals[:n], strict=True)
            for d in ds[: self.count]
            for offset in (-1, 1)
        ]
        negative.extend(v for row in rows[:n] for v in row[self.count :])
        self.band = bands(positive)
        if not self.band.any() or self.band.all():
            return
        self.net, self.mean = train(positive, negative, seed)
        inventory = []
        for row, ds in zip(rows, proposals, strict=True):
            ids = self.selected(row)["all"]
            inventory.append(tuple(np.bincount([ds[i][1] for i in ids], minlength=2)))
        self.expected = mode(inventory[:n])
        self.stability = [
            sum(sum(v) == self.count for v in part)
            for part in (inventory[:n], inventory[n:])
        ]
        self.active = sum(self.expected) == self.count and all(
            v >= 0.8 * size
            for v, size in zip(self.stability, [n, len(rows) - n], strict=True)
        )

    def summary(self):
        if not self.active:
            return "inactive-count"
        return "inventory " + " ".join(
            map(str, [self.count, *self.expected, *self.stability])
        )

    @torch.no_grad()
    def selected(self, row):
        if not row:
            return {key: [] for key in ("raw", "peak", "neural", "all")}
        x = np.stack(row)
        p = (
            self.net(normalize(torch.tensor(x)) - self.mean)
            .squeeze(1)
            .sigmoid()
            .numpy()
        )
        a = x[:, :129]
        ratio = a[:, self.band].max(1) / a[:, ~self.band].max(1).clip(min=0.001)
        return {
            "raw": np.arange(len(row)),
            "peak": np.flatnonzero(ratio > 1),
            "neural": np.flatnonzero(p > 0.5),
            "all": np.flatnonzero(ratio * p > 0.5),
        }

    @torch.no_grad()
    def options(self, image, points, prior):
        result = dict.fromkeys(self.methods, prior)
        if prior.any() or not self.nets:
            return result
        sample = length.observe(self.rest, image, points)
        ds = length.scan(*sample[:2], self.ts, None)
        return self.analyze(image, points, prior, sample, ds)

    def analyze(self, image, points, prior, sample, ds):
        result = dict.fromkeys(self.methods, prior)
        pair = length.describe(sample, ds[:2])
        if (
            pair is not None
            and pair[2][0] == pair[2][1]
            and "separate" in self.accepted(*pair)
        ):
            old = length.endpoints(prior.shape, ds[:2], self.lengths)
            result = dict.fromkeys(self.methods, old)
            result["prior"] = prior
        if not self.active or len(ds) <= self.count:
            return result
        g = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        for key, ids in self.selected(
            [spectrum(g, d, self.lengths) for d in ds]
        ).items():
            if len(ids) <= self.count:
                continue
            detections = [ds[i] for i in ids]
            labels = [d[1] for d in detections]
            result[key] = draw(prior.shape, detections, self.lengths, labels)
            if key == "all":
                result["template"] = draw(
                    prior.shape, detections, self.lengths, labels, self.expected
                )
                x = torch.tensor(
                    np.stack([length.profile(*sample[:2], d) for d in detections]),
                    dtype=torch.float32,
                )
                prob = length.predict(self.nets["original"], x).numpy()
                result["complete"] = draw(
                    prior.shape,
                    detections,
                    self.lengths,
                    assign(prob, self.expected),
                    self.expected,
                )
        return result
