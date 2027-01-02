"""Learn side damage and pixel outlines on aligned, repeating surfaces."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_occupancy_strip as strip
from .shared_outline_choice import Inspector as Previous
from .shared_repeat_pose import hypotheses, texture


def poses(image, model):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    for row in strip.strips(image, model):
        if row.quality < 0.62:
            continue
        candidates = hypotheses(gray, row.origin, model)
        j = np.argmax([p.score for p in candidates])
        pose = candidates[j]
        if pose.score > 0.64:
            yield pose, model.ends[j]


def features(crop):
    """Brightness, contrast in two directions and change across a repeat."""
    x = crop.astype("f")
    shift = np.pad(x[:, 4:] - x[:, :-4], ((0, 0), (2, 2)), mode="edge")
    return np.concatenate(
        [
            x / 100 - 1,
            (x - cv.blur(x, (5, 1))) / 20,
            (x - cv.blur(x, (1, 5))) / 20,
            shift / 30,
        ]
    )


def edit(pose, end, rng, *, pixels):
    """Simulate a chipped edge or distorted texture on an aligned normal part."""
    x = pose.crop.astype("f")
    if rng.random() < 0.5:
        x = x[::-1].copy()
    labels = np.zeros((2, x.shape[1]), "f")
    if not pixels and rng.random() >= 0.75:
        return features(x), labels
    c = rng.integers(33, end + 12)
    dy, dx = np.ogrid[:33, : x.shape[1]]
    if pixels:
        left, right = rng.integers(5, 50, size=2)
        width = np.where(dx < c, left, right)
    else:
        width = rng.integers(6, 28)
    h = rng.uniform(8, 21)
    mask = dy < h * (1 - np.abs(dx - c) / width).clip(0) ** rng.uniform(
        0.2 if pixels else 0.25, 1.3
    )
    if pixels:
        mask &= (dx >= 32) & (dx < end + 16)
        labels = mask[:24]
    else:
        labels[0] = mask[5]
    alpha = cv.GaussianBlur(mask.astype("f"), (0, 0), rng.uniform(0.4, 1.8))
    bg = rng.uniform(15, 100) + rng.uniform(0, 14 if pixels else 12) * cv.GaussianBlur(
        rng.standard_normal(x.shape).astype("f"), (3, 3), 0
    )
    if not pixels and rng.random() < 0.5:

        def warp(grid, scale):
            noise = rng.standard_normal((8, 32)).astype("f")
            return (grid + cv.resize(noise, x.shape[::-1]) * scale).astype("f")

        bg = cv.remap(
            x, warp(dx, 3), warp(dy, 4), cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT
        )
    return features(x * (1 - alpha) + bg * alpha), labels


@torch.random.fork_rng(devices=[])
def train(rows, seed, *, pixels, augment=None, steps=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    channels = 48 if pixels else 32
    net = nn.Sequential(
        nn.Conv1d(132, channels, 5, padding=2),
        nn.SiLU(),
        nn.Conv1d(channels, channels, 5, padding=4, dilation=2),
        nn.SiLU(),
        nn.Conv1d(channels, channels, 5, padding=8, dilation=4),
        nn.SiLU(),
        nn.Conv1d(channels, 24 if pixels else 2, 5, padding=2),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(steps if steps is not None else (400 if pixels else 500)):
        pairs = [
            edit(*rows[idx], rng, pixels=pixels)
            if augment is None
            else augment(*rows[idx], rng)
            for idx in rng.integers(len(rows), size=16)
        ]
        inputs, labels = zip(*pairs, strict=True)
        z = net(torch.tensor(np.stack(inputs)))
        loss = nn.functional.binary_cross_entropy_with_logits(
            z, torch.tensor(np.stack(labels)).float(), pos_weight=torch.tensor(5.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def repeating(crop):
    # Check both portions so damage in one can leave evidence in the other.
    return any(
        v[0] > 50 and v[1] > 0.28 for v in (texture(crop, 40), texture(crop, 105))
    )


@torch.no_grad()
def warning(net, crop):
    x = np.stack([features(crop), features(crop[::-1])])
    a, b = net(torch.tensor(x)).numpy()
    z = cv.blur(((a + b[::-1]) / 2)[:, 30:163], (5, 1))
    side, index = np.unravel_index(z.argmax(), z.shape)
    return float(z[side, index]), side, index + 30


@torch.no_grad()
def outline(net, crop, side, peak):
    view = crop[::-1] if side else crop
    scores = net(torch.tensor(features(view))[None])[0].numpy()
    mask = np.zeros_like(view)
    mask[:24] = scores > 0
    _, labels = cv.connectedComponents(mask)
    anchor = labels[5, peak]
    if not anchor:
        return np.zeros_like(mask)
    return ((labels[::-1] if side else labels) == anchor).astype("B")


def supported(crop, patch, peak):
    """Require central damage and a visible continuation beyond the warning."""
    radius = len(crop) // 3
    if not patch[radius:-radius].any():
        return False
    power, ratio = texture(crop, min(peak, crop.shape[1] - 40))[:2]
    return power > 50 and ratio > 0.28


def project(pose, mask, shape):
    u = pose.axis
    v = np.array([-u[1], u[0]])
    matrix = np.column_stack([u, v, pose.origin - 16 * (u + v)])
    return cv.warpAffine(mask.astype("f"), matrix, shape[::-1]) > 0.5


@dataclass
class Damage:
    model: strip.Shortfall
    detector: nn.Module
    segmenter: nn.Module
    limits: tuple

    @staticmethod
    def aligned(model, images, valid):
        if (
            model is None
            or not len(valid)
            or not 98 <= model.ends[0] <= 104
            or model.ends[1] > 162
        ):
            return [], []
        rows = [item for image in images for item in poses(image, model)]
        held = [item for image in valid for item in poses(image, model)]
        return rows, held

    @classmethod
    def learn(cls, model, images, valid, seed):
        return cls.fit(model, *cls.aligned(model, images, valid), seed)

    @classmethod
    def fit(cls, model, rows, held, seed):
        if not rows or not held:
            return None
        detector = train(rows, seed, pixels=False)
        scores = [
            (warning(detector, p.crop)[0], repeating(p.crop)) for p, _ in rows + held
        ]
        if not any(ok for _, ok in scores):
            return None
        limits = max(s for s, _ in scores), max(s for s, ok in scores if ok)
        return cls(model, detector, train(rows, seed, pixels=True), limits)

    def options(self, image, prior):
        return self.decide(poses(image, self.model), prior)

    def decide(self, rows, prior):
        out = dict.fromkeys(("prior", "unchecked", "window", "texture", "joint"), prior)
        if prior.any():
            return out
        for key in ("unchecked", "window", "texture", "joint"):
            out[key] = prior.copy()
        for pose, _ in rows:
            score, side, peak = warning(self.detector, pose.crop)
            checked = score > self.limits[1] and repeating(pose.crop)
            if score <= self.limits[0] and not checked:
                continue
            patch = outline(self.segmenter, pose.crop, side, peak)
            mask = project(pose, patch, prior.shape)
            if score > self.limits[0]:
                out["unchecked"] |= mask
            if checked:
                window = np.zeros_like(patch)
                window[:16, peak - 16 : peak + 17] = 1
                out["window"] |= project(
                    pose, window[::-1] if side else window, prior.shape
                )
                out["texture"] |= mask
                if supported(pose.crop, patch, peak):
                    out["joint"] |= mask
        return out


@dataclass
class Inspector:
    base: Previous
    damage: Damage | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = Previous.learn(sources, images, valid, seed)
        return cls(base, Damage.learn(strip.find_model(base), images, valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.damage is None else self.damage.options(image, prior)["joint"]
        )
