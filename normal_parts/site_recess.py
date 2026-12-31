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


def reliability(error, interior):
    """Geometric mean of exp(-squared error) across healthy photos."""
    return interior * np.exp(-np.mean(error**2, axis=0))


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
    weights: np.ndarray
    use_weights: bool = False
    names = ("recess_median", "recess_learned", "recess_weighted", "recess_selected")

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
        interior = (model[0] > 0) & (model[0] < extent)
        if not interior.any():
            return None
        # The first two outputs reproduce the hard eligibility controls.
        valid = (
            interior & (np.abs(error).max(0) <= 3) & (np.mean(error**2, axis=0) <= 1)
        )
        weights = reliability(error, interior)
        limits = np.array(
            [
                scores(x, weight, (h, w)).max() + 1
                for x, weight in (
                    (healthy - model[0], valid),
                    (error, valid),
                    (error, weights),
                )
            ]
        )
        result = cls(cut, background, model, valid, limits, weights)
        validation = image_check(result, val, seed=17)
        if len(validation):
            fixed, weighted = validation.mean(0)
            result.use_weights = bool(weighted > fixed)
        return result

    def options(self, im, prior):
        raw = profile(im, self.cut)
        outputs = []
        inferred = predict(self.model, raw[None])[0]
        for expected, weight, limit in zip(
            (self.model[0], inferred, inferred),
            (self.valid, self.valid, self.weights),
            self.limits,
            strict=True,
        ):
            score = scores((raw - expected)[None], weight, prior.shape)[0]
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
        return [*outputs, outputs[2 if self.use_weights else 1]]


def _stretches(model, shape):
    mid, scale, _ = model.model
    h, w = shape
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
    return width, candidates


def reconstruction_check(model, images, seed=17):
    """Hide a contiguous section of each healthy profile and measure depth error."""
    rng = np.random.default_rng(seed)
    width, candidates = _stretches(model, images[0].shape[:2])
    mid = model.model[0]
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


def displacement_check(model, images, seed=17):
    """Compare peak localization for four artificial recesses per healthy profile.

    Rows give correct peaks, misplaced peaks and trial count for hard and soft
    weighting respectively. This tests the profile stage before pixel review.
    """
    shape = images[0].shape[:2]
    width, starts = _stretches(model, shape)
    if not starts:
        return np.zeros((2, 3), dtype=int)
    rng = np.random.default_rng(seed)
    held = np.stack([profile(im, model.cut) for im in images])
    raw = np.repeat(held, 4, 0)
    offset = np.arange(raw.shape[1])[None, :] - rng.choice(starts, len(raw))[:, None]
    target = (offset >= 0) & (offset < width)
    raw += target * rng.integers(3, 16, (len(raw), 1)).astype("f")
    error = raw - predict(model.model, raw)
    counts = []
    for weight, limit in zip(
        (model.valid, model.weights), model.limits[1:], strict=True
    ):
        field = scores(error, weight, shape)
        detected = field.max(1) > limit
        hit = target[np.arange(len(raw)), field.argmax(1)]
        counts.append(((detected & hit).sum(), (detected & ~hit).sum(), len(raw)))
    return np.array(counts)


def notches(model, images, seed):
    """Yield a synthetic notch and its pixel mask on each eligible image."""
    rng = np.random.default_rng(seed)
    shape = images[0].shape[:2]
    width, starts = _stretches(model, shape)
    if not starts:
        return
    empty = np.zeros(shape, bool)
    for im in images:
        a = int(rng.choice(starts))
        damaged = im.copy()
        target = empty.copy()
        for side, edge in zip(
            (target, target[::-1], target.T, target.T[::-1]),
            depth(im, model.cut),
            strict=True,
        ):
            if a < side.shape[1]:
                start = edge[a : a + width]
                break
            a -= side.shape[1]
        height = rng.integers(3, 16)
        length = np.rint(height * np.sin(np.linspace(0, np.pi, width))).astype(int)
        pos = np.arange(len(side))[:, None]
        side[:, a : a + width] = (pos >= start) & (pos < start + length)
        target &= gray(im) > model.cut
        if not target.any():
            continue
        damaged[target] = (
            np.median(im[gray(im) <= model.cut], axis=0)
            if (gray(im) <= model.cut).any()
            else 0
        )
        yield damaged, target


def image_check(model, images, seed=23):
    """Cut an artificial notch from one edge and score the entire mask."""
    result = []
    for damaged, target in notches(model, images, seed):
        masks = model.options(damaged, np.zeros_like(target))[1:3]
        result.append(
            [200 * (out & target).sum() / (out.sum() + target.sum()) for out in masks]
        )
    return np.asarray(result).reshape(-1, 2)
