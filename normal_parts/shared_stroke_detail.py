"""Recover each of the four pixel positions behind a stroke response."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .shared_filaments import threadedit, threadinput
from .shared_stroke_weights import Inspector as Previous


@torch.no_grad()
def encode(net, images):
    x = threadinput(images)
    if x.shape[-2] % 2 or x.shape[-1] % 2:
        x = F.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2), mode="replicate")
    features = net[:-1](x)
    logits = net[-1](features)
    return torch.cat([features, F.pixel_unshuffle(x, 2), logits], 1), logits


def targets(masks, full):
    y = torch.from_numpy(np.stack(masks)).float()[:, None]
    return F.pixel_unshuffle(y, 2) if full else y[:, :, ::2, ::2].expand(-1, 4, -1, -1)


@torch.random.fork_rng(devices=[])
def train(net, images, seed, steps=300, *, full=True):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 9000)
    head = nn.Sequential(
        nn.Conv2d(41, 24, 3, padding=1), nn.SiLU(), nn.Conv2d(24, 4, 1)
    )
    opt = torch.optim.AdamW(head.parameters(), lr=0.004)
    for _ in range(steps):
        batch = []
        for i in rng.integers(len(images), size=10):
            im = images[i]
            y, x = rng.integers(np.array(im.shape[:2]) - 96 + 1)
            batch.append(threadedit(im[y : y + 96, x : x + 96], rng))
        patches, masks = zip(*batch, strict=True)
        features, _ = encode(net, patches)
        logits = head(features)
        loss = F.binary_cross_entropy_with_logits(
            logits, targets(masks, full), pos_weight=torch.tensor(2.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return head.eval()


@torch.no_grad()
def predict(net, head, images):
    features, z = encode(net, images)
    h, w = images[0].shape[:2]
    return z[:, 0].numpy(), F.pixel_shuffle(head(features), 2)[:, 0, :h, :w].numpy()


def grow(prior, z, level):
    _, labels = cv.connectedComponents((z > level).astype("B"))
    selected = np.unique(labels[prior])
    return prior | np.isin(labels, selected[selected != 0])


def exercise(net, heads, images, seed):
    """Reuse the original edit generator, retaining all target pixels."""
    rng = np.random.default_rng(seed)
    for im in images:
        batch = []
        for _ in range(4):
            y, x = rng.integers(np.array(im.shape[:2]) - 96 + 1)
            batch.append(threadedit(im[y : y + 96, x : x + 96], rng))
        patches, masks = zip(*batch, strict=True)
        features, original = encode(net, patches)
        with torch.no_grad():
            scores = [
                F.pixel_shuffle(head(features), 2)[:, 0].numpy() for head in heads
            ]
        for z, *rest in zip(original[:, 0].numpy(), *scores, masks, strict=True):
            raw = cv.resize(z, (96, 96))
            prior = cv.resize((z > 0).astype("f"), (96, 96)) > 0.5
            yield prior, [raw, *rest[:-1]], rest[-1] > 0


def dice(pred, truth):
    return float(200 * (pred & truth).sum() / (pred.sum() + truth.sum()))


def calibrate(examples):
    levels = np.arange(-4.0, 2.01, 0.5)
    scores = []
    for p, maps, truth in examples:
        if p.any():
            scores.append([[dice(grow(p, z, t), truth) for t in levels] for z in maps])
    if not scores:
        return None
    return levels[np.mean(scores, 0).argmax(1)]


def coarse_mask(prior):
    """Only revisit warnings that round-trip exactly through the original grid."""
    if not prior.any() or any(v % 2 for v in prior.shape):
        return None
    small = (
        cv.resize(prior.astype("f"), None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
        > 0.5
    )
    if np.array_equal(cv.resize(small.astype("f"), prior.shape[::-1]) > 0.5, prior):
        return small
    return None


def matches(small, z):
    _, labels = cv.connectedComponents((z > 0).astype("B"))
    selected = np.unique(labels[small])
    return 0 not in selected and np.array_equal(small, np.isin(labels, selected))


def dilate(p):
    return (
        cv.dilate(p.astype("B"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))) > 0
    )


class Review:
    def __init__(self, net, heads, levels):
        self.net = net
        self.heads = heads
        self.levels = levels

    @classmethod
    def learn(cls, net, images, seed, controls=False):
        heads = [
            train(net, images[:96], seed, full=flag)
            for flag in ((False, True) if controls else (True,))
        ]
        levels = calibrate(exercise(net, heads, images[:96], seed + 10000))
        return None if levels is None else cls(net, heads, levels)

    def options(self, image, prior):
        names = (
            ("coarse", "sampled", "full")
            if len(self.heads) == 2
            else ("coarse", "full")
        )
        out = dict.fromkeys(("prior", "dilation", *names), prior)
        small = coarse_mask(prior)
        if small is None:
            return out
        features, z = encode(self.net, [image])
        raw = z[0, 0].numpy()
        if not matches(small, raw):
            return out
        out["dilation"] = dilate(prior)
        with torch.no_grad():
            maps = [
                cv.resize(raw, prior.shape[::-1]),
                *[
                    F.pixel_shuffle(head(features), 2)[0, 0].numpy()
                    for head in self.heads
                ],
            ]
        for k, m, level in zip(names, maps, self.levels, strict=True):
            out[k] = grow(prior, m, level)
        return out


class Inspector:
    def __init__(self, base, review):
        self.base = base
        self.review = review

    @classmethod
    def learn(cls, sources, images, valid, seed, *, extra=()):
        previous = Previous.learn(sources, images, valid, seed, extra=extra)
        if previous.review is None:
            return cls(previous, None)
        return cls(previous, Review.learn(previous.review.base.net, images, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.review is None else self.review.options(image, prior)["full"]
        )
