"""Reconstruct missing sections of a product's exterior from healthy profiles."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_silhouette import depth, gray


def profile(im, cut):
    return np.concatenate(depth(im, cut)).astype("f")


def fit(raw, seed):
    mid = np.median(raw, axis=0)
    scale = np.maximum(1, raw.std(0))
    a = torch.from_numpy(((raw - mid) / scale).clip(-3, 3))
    width = a.shape[1]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(width, 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, width),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(250):
            x = a[torch.randint(len(a), (32,))]
            mask = (
                torch.rand(32, 40).repeat_interleave((width + 39) // 40, 1)[:, :width]
                < 0.25
            )
            loss = nn.functional.smooth_l1_loss(net(x.masked_fill(mask, 0)), x)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return mid, scale, net.eval()


@torch.no_grad()
def predict(model, raw):
    mid, scale, net = model
    x = torch.from_numpy(((raw - mid) / scale).clip(-3, 3))
    return mid + scale * net(x).numpy()


def scores(error, valid, shape):
    h, w = shape
    width = round(((h + w) / 2) ** 0.5)
    sides = np.split(error * valid, [w, 2 * w, 2 * w + h], axis=1)
    return np.hstack(
        [cv.blur(x, (width, 1), borderType=cv.BORDER_CONSTANT) for x in sides]
    )


def outline(raw, expected, peak, shape):
    out = np.zeros(shape, bool)
    for side in (out, out[::-1], out.T, out.T[::-1]):
        width = side.shape[1]
        if peak < width:
            start = np.rint(expected[:width]).clip(0, len(side))
            gap = raw[:width] > start
            if gap[peak]:
                left = np.flatnonzero(~gap[:peak])
                right = np.flatnonzero(~gap[peak:])
                lo = left[-1] + 1 if len(left) else 0
                hi = peak + right[0] if len(right) else width
                pos = np.arange(len(side))[:, None]
                side[:, lo:hi] = (pos >= start[lo:hi]) & (pos < raw[lo:hi])
            break
        peak -= width
        raw = raw[width:]
        expected = expected[width:]
    return out


@dataclass
class Recess:
    cut: float
    background: float
    model: tuple
    valid: np.ndarray
    limits: np.ndarray
    names = ("recess_median", "recess_learned")

    @classmethod
    def learn(cls, train, val, seed):
        if not len(train) or not len(val):
            return None
        shade = np.concatenate([gray(im[::16, ::16]) for im in train])
        cut = cv.threshold(shade, 0, 255, cv.THRESH_OTSU)[0]
        background = (np.median(shade[shade <= cut]) + cut) / 2
        raw = np.stack([profile(im, cut) for im in train])
        model = fit(raw, seed)
        healthy = np.vstack([raw, [profile(im, cut) for im in val]])
        error = healthy - predict(model, healthy)
        h, w = train[0].shape[:2]
        extent = np.repeat([h, w], [2 * w, 2 * h])
        valid = (
            (np.abs(error).max(0) <= 3)
            & (np.mean(error**2, axis=0) <= 1)
            & (model[0] > 0)
            & (model[0] < extent)
        )
        if not valid.any():
            return None
        limits = np.array(
            [scores(x, valid, (h, w)).max() + 1 for x in (healthy - model[0], error)]
        )
        return cls(cut, background, model, valid, limits)

    def options(self, im, prior):
        raw = profile(im, self.cut)
        outputs = []
        for expected, limit in zip(
            (self.model[0], predict(self.model, raw[None])[0]), self.limits, strict=True
        ):
            score = scores((raw - expected)[None], self.valid, prior.shape)[0]
            if score.max() <= limit:
                outputs.append(prior)
                continue
            patch = outline(raw, expected, score.argmax(), prior.shape)
            if not patch.any() or np.median(gray(im)[patch]) > self.background:
                outputs.append(prior)
                continue
            if prior.any() and (
                patch.sum() >= prior.sum() or (patch & prior).sum() * 2 <= patch.sum()
            ):
                outputs.append(prior)
                continue
            outputs.append(patch)
        return outputs


def reconstruction_check(model, images, seed=17):
    """Hide a contiguous section of each healthy profile and measure depth error."""
    rng = np.random.default_rng(seed)
    mid, scale, _ = model.model
    h, w = images[0].shape[:2]
    width = round(((h + w) / 2) ** 0.5)
    valid = (mid > 0) & (mid < np.repeat([h, w], [2 * w, 2 * h])) & (scale <= 4)
    start = 0
    candidates = []
    for size in (w, w, h, h):
        if size >= width:
            count = np.convolve(
                valid[start : start + size], np.ones(width), mode="valid"
            )
            candidates.extend(start + np.flatnonzero(count == width))
        start += size
    if not candidates:
        return np.empty((0, 2))
    results = []
    for image in images:
        a = int(rng.choice(candidates))
        span = slice(a, a + width)
        raw = profile(image, model.cut)
        hidden = raw.copy()
        hidden[span] = mid[span]
        inferred = predict(model.model, hidden[None])[0]
        results.append([np.mean(np.abs(raw[span] - x[span])) for x in (mid, inferred)])
    return np.asarray(results)
