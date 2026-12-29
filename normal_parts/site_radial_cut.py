"""Inspect radial damage on discovered components, including the area beyond each crop."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import site_exposure
from .site_interior import centers
from .site_scar import channels


def unwrap(im, p, r):
    p = np.asarray(p, dtype="f")
    t = np.arange(360, dtype="f") * (np.pi / 180)
    d = np.arange(40, 112, dtype="f")[:, None] * (r / 64)
    return cv.remap(
        im,
        p[0] + np.cos(t) * d,
        p[1] + np.sin(t) * d,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REFLECT,
    )


def simulate(im, rng, *, full=False, fade=0):
    x0 = rng.integers(360)
    c = np.roll(im, 36 - x0, axis=1)[:, :72].copy()
    y, x = np.indices((72, 72))
    x = x - 36 - rng.uniform(-10, 10) - (y - 20) * rng.uniform(-0.22, 0.22)
    top = rng.uniform(0, 20)
    end = rng.uniform(31, 56)
    w = rng.uniform(2, 7)
    d = np.minimum.reduce(
        [(y - top), (end - y), w * np.clip((y - top) / 12, 0.1, 1) - abs(x)]
    )
    a = np.clip(d * 0.6 + 0.5, 0, 1)
    if rng.random() < 0.30:
        a *= 0
    dark = c * rng.uniform(0.15, 0.80)
    out = np.clip(c + (dark - c) * a[..., None], 0, 255).astype("B")
    if fade > 0:
        # Keep the target and random draws identical to the constant-shadow edit.
        depth = cv.distanceTransform((a > 0).astype("B"), cv.DIST_L2, 5)
        strength = np.minimum(depth / fade, 1)
        out = (c + (out.astype("f") - c) * strength[..., None]).astype("B")
    if full:
        strip = np.roll(im, 36 - x0, axis=1)
        target = np.zeros(im.shape[:2], "f")
        strip[:, :72] = out
        target[:, :72] = a
        return np.roll(strip, x0 - 36, axis=1), np.roll(target, x0 - 36, axis=1)
    return out, a.astype("f")


@torch.random.fork_rng(devices=[])
def fit(strips, seed, *, edit=simulate):
    rng = np.random.default_rng(seed)
    rows = []
    for im in strips:
        c, mask = edit(im, rng)
        rows.append(
            np.vstack(
                [
                    channels(cv.resize(c, (36, 36), interpolation=cv.INTER_AREA)),
                    cv.resize(mask, (36, 36), interpolation=cv.INTER_AREA)[None],
                ]
            )
        )
    data = torch.from_numpy(np.stack(rows))
    nn = torch.nn
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(7, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=(3, 1), dilation=(3, 1)),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=(5, 2), dilation=(5, 2)),
        nn.SiLU(),
        nn.Conv2d(16, 1, 1),
    ).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(400):
        b = data[torch.randint(len(data), (16,))]
        loss = nn.functional.binary_cross_entropy_with_logits(net(b[:, :7]), b[:, 7:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def fields(net, ims):
    out = []
    for j in range(0, len(ims), 32):
        b = np.stack(
            [
                channels(
                    np.pad(
                        cv.resize(im, (180, 36), interpolation=cv.INTER_AREA),
                        ((0, 0), (12, 12), (0, 0)),
                        mode="wrap",
                    )
                )
                for im in ims[j : j + 32]
            ]
        )
        out.extend(net(torch.from_numpy(b)).sigmoid()[:, 0, :, 12:-12].numpy())
    return np.stack(out)


def responses(m):
    smooth = cv.blur(m, (1, 13))[:20]
    # Compare along the angular axis, including across the polar seam.
    return np.stack(
        [smooth]
        + [
            smooth - np.maximum(np.roll(smooth, k, 1), np.roll(smooth, -k, 1))
            for k in range(1, 9)
        ]
    )


def calibration_hits(net, strips, limits, seed=83):
    """Count alarms whose strongest point falls on a simulated edit."""
    rng = np.random.default_rng(seed)
    edits = [simulate(strip, rng, full=True) for strip in strips]
    predictions = fields(net, [im for im, _ in edits])
    hits = np.zeros(len(limits), int)
    for m, (_, mask) in zip(predictions, edits, strict=True):
        scores = responses(m).reshape(len(limits), -1)
        target = cv.resize(mask, (180, 36), interpolation=cv.INTER_AREA)[:20] > 0.5
        hits += (scores.max(1) > limits) & target.ravel()[scores.argmax(1)]
    return hits, sum(mask.any() for _, mask in edits)


def _centered_region(m, score, threshold):
    y, x = np.unravel_index(score.argmax(), score.shape)
    # Center the winning angle so a cut crossing zero stays connected.
    shift = 90 - int(x)
    _, labels = cv.connectedComponents((np.roll(m, shift, 1) > threshold).astype("B"))
    label = labels[y, 90]
    return (labels == label) & (label != 0), shift


def connected(m, score, threshold=0.5):
    mask, shift = _centered_region(m, score, threshold)
    return np.roll(mask, -shift, 1)


def project(shape, p, r, m, score, threshold=0.5):
    mask, shift = _centered_region(m, score, threshold)
    if not mask.any():
        return np.zeros(shape, bool)
    yy, xx = np.indices(shape, dtype="f")
    yy -= p[1]
    xx -= p[0]
    angle = (np.arctan2(yy, xx) * (90 / np.pi) + shift - 0.25) % 180
    radius = (np.hypot(xx, yy) * (64 / r) - 40.5) / 2
    return cv.remap(mask.astype("f"), angle, radius, cv.INTER_LINEAR) > 0.5


def strips(images, support):
    return [unwrap(im, p, support.scale) for im in images for p in centers(im, support)]


@dataclass
class RadialCut:
    support: object
    net: torch.nn.Module
    limits: np.ndarray
    offset: int = 0

    @classmethod
    def learn(cls, train, validation, seed):
        support = site_exposure.discover(
            site_exposure.fit(site_exposure.downsample(train), seed), train
        )
        if support is None:
            return None
        a = strips(train, support)
        b = strips(validation, support)
        if not a or not b:
            return None
        net = fit(a, seed)
        limits = np.max(
            [[v.max() for v in responses(m)] for m in fields(net, a + b)], 0
        )
        hits, _ = calibration_hits(net, b, limits)
        return cls(support, net, limits, int(hits.argmax()))

    def options(self, image, prior):
        if prior.any():
            return prior, prior
        result = [np.zeros_like(prior), np.zeros_like(prior)]
        points = centers(image, self.support)
        if not points:
            return prior, prior
        r = self.support.scale
        maps = fields(self.net, [unwrap(image, p, r) for p in points])
        for p, m in zip(points, maps, strict=True):
            scores = responses(m)
            for out, index in zip(result, (0, self.offset), strict=True):
                v, t = scores[index], self.limits[index]
                if v.max() > t:
                    out |= project(prior.shape, p, r, m, v)
        return tuple(result)

    def predict(self, image, prior):
        return self.options(image, prior)[1]
