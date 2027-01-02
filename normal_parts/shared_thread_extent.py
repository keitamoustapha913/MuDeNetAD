"""Learn the extent of missing and distorted material around a surface warning."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .shared_thread_context import Context, thread

LEVELS = (-2, -1, 0, 1, 2, 3)
MODES = ("previous", "default", "union", "joint")


def deform(pose, end, rng):
    """Disturb the remaining surface alongside an irregular missing section."""
    x = pose.crop.astype("f")
    if rng.random() < 0.5:
        x = x[::-1].copy()
    h, w = x.shape
    yy, xx = np.mgrid[:h, :w].astype("f")
    center = rng.integers(32, end + 16)
    left, right = rng.integers(12, 56, size=2)
    span = np.where(xx < center, left, right)
    radius = rng.uniform(12, 25)

    def noise(n, m):
        return cv.resize(rng.standard_normal((n, m)).astype("f"), (w, h))

    edge = (
        radius * (1 - abs(xx - center) / span).clip(0) ** rng.uniform(0.1, 1.3)
        + noise(3, 30) * 1.5
    )
    mask = (
        (yy < edge)
        & (yy >= rng.uniform(-2, 6))
        & (xx >= 32)
        & (xx < end + 16)
        & (abs(xx - center) < span)
    )
    warped = cv.remap(
        x,
        xx + noise(7, 38) * 3,
        yy + noise(7, 38) * 5,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REFLECT,
    )
    cut = yy < edge * rng.uniform(0, 1.1) + noise(3, 18) * 2
    bg = rng.uniform(25, 95) + noise(4, 22) * 8
    donor = np.where(cut, bg, warped + noise(6, 25) * rng.uniform(0, 25))
    alpha = cv.GaussianBlur(mask.astype("f"), (0, 0), rng.uniform(0.35, 1.1))
    return thread.features(np.clip(x * (1 - alpha) + donor * alpha, 0, 255)), mask[:24]


def mixed(pose, end, rng):
    return (
        deform(pose, end, rng)
        if rng.random() < 0.7
        else thread.edit(pose, end, rng, pixels=True)
    )


def simulated(pose, end, rng, *, distorted):
    x, y = (
        deform(pose, end, rng)
        if distorted
        else thread.edit(pose, end, rng, pixels=True)
    )
    return np.rint((x[:33] + 1) * 100).clip(0, 255).astype("B"), np.pad(
        y, ((0, 9), (0, 0))
    )


def connected(scores, mask, level):
    """Retain components touching the original warning and preserve it on abstention."""
    patch = np.zeros_like(mask, dtype="B")
    patch[: len(scores)] = scores > level
    _, labels = cv.connectedComponents(patch)
    ids = np.unique(labels[mask > 0])
    ids = ids[ids > 0]
    return np.isin(labels, ids).astype("B") if len(ids) else mask


@torch.no_grad()
def response(model, crop, prior):
    lower = np.where(prior)[0].mean() > len(crop) // 2
    view = crop[::-1] if lower else crop
    scores = model(torch.tensor(thread.features(view))[None])[0].numpy()
    return lower, scores


def refine(field, prior, level):
    lower, scores = field
    mask = connected(scores, prior[::-1] if lower else prior, level)
    return mask[::-1] if lower else mask


def dice(mask, truth):
    return 200 * np.count_nonzero(mask & truth) / max(1, int(mask.sum() + truth.sum()))


def calibrate(context, net, held, seed):
    rows = []
    for distorted, offset in [(True, 14), (False, 11)]:
        rng = np.random.default_rng(seed + offset)
        for p, end in held:
            if not thread.repeating(p.crop):
                continue
            crop, truth = simulated(p, end, rng, distorted=distorted)
            prior = context.select(crop)["joint"]
            if not prior.any():
                continue
            field = response(net, crop, prior)
            rows.append(
                [
                    dice(prior, truth),
                    *[dice(refine(field, prior, v), truth) for v in LEVELS],
                ]
            )
    if not rows:
        return None
    best = np.mean(rows, 0).argmax()
    return LEVELS[best - 1] if best else None


@dataclass
class Extent:
    context: Context
    net: torch.nn.Module
    level: int | None

    @classmethod
    def learn(cls, model, images, valid, seed):
        rows, held = thread.Damage.aligned(model, images, valid)
        check = thread.Damage.fit(model, rows, held, seed)
        if check is None:
            return None
        context = Context.fit(check, rows + held)
        net = thread.train(rows, seed, pixels=True, augment=mixed, steps=450)
        return cls(context, net, calibrate(context, net, held, seed))

    def select(self, crop):
        previous = self.context.select(crop)["joint"]
        out = dict.fromkeys(MODES, previous)
        if not previous.any():
            return out
        field = response(self.net, crop, previous)
        out["default"] = refine(field, previous, 0)
        if self.level is not None:
            out["joint"] = refine(field, previous, self.level)
            out["union"] = previous | out["joint"]
        return out

    def decide(self, rows, prior, *, compare=True):
        modes = MODES if compare else ("joint",)
        out = dict.fromkeys(("prior", *modes), prior)
        if prior.any():
            return out
        if self.context.verified is None:
            old = self.context.decide(rows, prior, compare=False)["joint"]
            out.update(dict.fromkeys(modes, old))
            return out
        for name in modes:
            out[name] = prior.copy()
        for pose, _ in rows:
            masks = self.select(pose.crop)
            for name in modes:
                if masks[name].any():
                    out[name] |= thread.project(pose, masks[name], prior.shape)
        return out

    def options(self, image, prior, *, compare=True):
        return self.decide(
            thread.poses(image, self.context.check.model), prior, compare=compare
        )


@dataclass
class Inspector:
    base: thread.Previous
    extent: Extent | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = thread.Previous.learn(sources, images, valid, seed)
        return cls(
            base, Extent.learn(thread.strip.find_model(base), images, valid, seed)
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.extent is None
            else self.extent.options(image, prior, compare=False)["joint"]
        )
