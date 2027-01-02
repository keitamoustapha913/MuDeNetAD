"""Learn the colors, dark areas and texture of discovered loose materials."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import shared_trim as previous
from .shared_blends import Blends, loose_material, select, variability
from .shared_surface_swap import scarin, train


def occlude(im, _donor, rng):
    """Simulate a foreign strip with varying color, texture and softness."""
    h, w = im.shape[:2]
    canvas = np.zeros((h, w), "f")
    center = rng.integers(10, w - 10, 2)
    angle = rng.uniform(0, np.pi)
    span = rng.uniform(10, 65) * np.array([np.cos(angle), np.sin(angle)])
    width = int(rng.integers(2, 22))
    cv.line(
        canvas,
        tuple(np.rint(center - span).astype(int)),
        tuple(np.rint(center + span).astype(int)),
        1,
        width,
    )
    alpha = cv.GaussianBlur(canvas, (0, 0), rng.uniform(0.4, 1.5))[..., None]
    color = rng.uniform(0, 225) * 0.8 + rng.uniform(0, 255, 3) * 0.2
    field = cv.resize(rng.standard_normal((6, 6)).astype("f"), (w, h))[..., None]
    patch = (
        color
        + rng.uniform(0, 16) * field
        + rng.uniform(0, 10) * rng.standard_normal((h, w, 1))
    )
    return np.clip(im * (1 - alpha) + patch * alpha, 0, 255).astype("B"), canvas


def regions(images, masks):
    interior = [m for m in masks if not (m[[0, -1]].any() or m[:, [0, -1]].any())]
    return [
        cv.resize(m.astype("B"), images[0].shape[1::-1], interpolation=cv.INTER_NEAREST)
        > 0
        for m, stats in zip(interior, variability(images, interior), strict=True)
        if loose_material(*stats)
    ]


def fit_net(images, masks, seed):
    rng = np.random.default_rng(seed)
    bank = []
    for mask in masks:
        y, x = np.where(mask)
        for im in images:
            for i in rng.integers(len(y), size=10):
                a = np.clip(y[i] - 40, 0, len(im) - 80)
                b = np.clip(x[i] - 40, 0, im.shape[1] - 80)
                bank.append(im[a : a + 80, b : b + 80])
    return train(bank, bank, seed, steps=450, edit=occlude)


@torch.no_grad()
def response(net, im):
    return net(scarin([im]))[0, 0].numpy()


def calibration(net, valid, masks, seed):
    rng = np.random.default_rng(seed)
    scores = []
    for mask in masks:
        y, x = np.where(mask)
        for im in valid:
            for idx in rng.integers(len(y), size=3):
                i = np.clip(y[idx] - 40, 0, len(im) - 80)
                j = np.clip(x[idx] - 40, 0, im.shape[1] - 80)
                edit, truth = occlude(im[i : i + 80, j : j + 80], None, rng)
                z = response(net, edit)
                vals = []
                for level in [0, 1, 2, 3]:
                    p = cv.resize((z > level).astype("f"), (80, 80)) > 0.5
                    vals.append(200 * (truth * p).sum() / (truth.sum() + p.sum()))
                scores.append(vals)
    return np.mean(scores, 0)


def codes(image):
    """Quantize each channel to six bits after mild smoothing."""
    b, g, r = cv.split(cv.blur(image, (3, 3)).astype("i"))
    return (b // 4) * 4096 + (g // 4) * 64 + r // 4


def components(binary):
    _, labels, stats, _ = cv.connectedComponentsWithStats(binary.astype("B"))
    sizes = stats[:, cv.CC_STAT_AREA].copy()
    sizes[0] = 0
    return sizes[labels]


def depth(g, mask, cut):
    return cv.distanceTransform(((g < cut) & mask).astype("B"), cv.DIST_L2, 5)


def dark(g, mask, cut, limit):
    d = depth(g, mask, cut)
    if d.max() <= limit + 1:
        return np.zeros_like(mask)
    _, cc = cv.connectedComponents((d > 0).astype("B"))
    return np.isin(cc, np.unique(cc[d > limit]))


def evidence(z, mask):
    n, labels = cv.connectedComponents((z > 3).astype("B"))
    mass = np.bincount(labels[mask], weights=z[mask], minlength=n)
    mass[0] = 0
    return mass[labels]


def grow(z, seeds, level):
    _, labels = cv.connectedComponents((z > level).astype("B"))
    ids = np.unique(labels[seeds])
    return np.isin(labels, ids[ids > 0])


@dataclass
class Material:
    mask: np.ndarray
    hist: np.ndarray
    cut: float
    limits: np.ndarray

    @classmethod
    def learn(cls, mask, images, valid, responses):
        hist = sum(np.bincount(codes(im)[mask], minlength=64**3) for im in images)
        cut = np.percentile(
            np.concatenate([cv.cvtColor(im, cv.COLOR_BGR2GRAY)[mask] for im in images]),
            5,
        )
        limits = np.zeros(4)
        obj = cls(mask, hist, cut, limits)
        for im, z in zip([*images, *valid], responses, strict=True):
            gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            count = hist[codes(im)]
            scores = [components((count < r) & mask).max() for r in (1, 10)]
            scores.extend(
                [depth(gray, mask, cut).max(), evidence(z, mask[::2, ::2]).max()]
            )
            np.maximum(limits, scores, out=limits)
        return obj


def bounds(masks):
    h, w = masks[0].shape
    x, y, a, b = cv.boundingRect(np.any(masks, 0).astype("B"))
    return (
        slice(max(0, y - 28), min(h, y + b + 28)),
        slice(max(0, x - 28), min(w, x + a + 28)),
    )


@dataclass
class Loose:
    area: tuple
    net: torch.nn.Module
    materials: list
    calibration_scores: np.ndarray

    @classmethod
    def learn(cls, images, valid, seed):
        if not len(images) or not len(valid) or min(images[0].shape[:2]) < 80:
            return None
        blends = select(images, Blends.learn(images, valid, seed))
        if blends is None:
            return None
        masks = regions(images, blends.masks)
        if not masks:
            return None
        area = bounds(masks)
        net = fit_net(images, masks, seed)
        levels = calibration(net, valid, masks, seed)
        crops = [im[area] for im in images]
        held = [im[area] for im in valid]
        responses = [response(net, im) for im in [*crops, *held]]
        materials = [Material.learn(m[area], crops, held, responses) for m in masks]
        return cls(area, net, materials, levels)

    def options(self, image, prior):
        out = dict.fromkeys(
            (
                "prior",
                "unseen",
                "rare",
                "dark",
                "wide",
                "neural",
                "statistical",
                "joint",
            ),
            prior,
        )
        if prior.any():
            return out
        im = image[self.area]
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        q = codes(im)
        z = response(self.net, im)
        seeds = np.zeros_like(z, bool)
        for key in ("unseen", "rare", "dark", "wide", "neural"):
            out[key] = prior.copy()
        for mat in self.materials:
            mask = mat.mask
            count = mat.hist[q]
            for key, level, limit in zip(
                ("unseen", "rare"), (1, 10), mat.limits[:2], strict=True
            ):
                out[key][self.area] |= components((count < level) & mask) > limit
            out["dark"][self.area] |= dark(gray, mask, mat.cut, mat.limits[2])
            half = mask[::2, ::2]
            seeds |= (evidence(z, half) > mat.limits[3]) & half
        for key, level in [
            ("wide", 0),
            ("neural", int(self.calibration_scores.argmax())),
        ]:
            out[key][self.area] = (
                cv.resize(grow(z, seeds, level).astype("f"), im.shape[1::-1]) > 0.5
            )
        out["statistical"] = out["rare"] | out["dark"]
        out["joint"] = out["statistical"] | out["neural"]
        return out


@dataclass
class Inspector:
    base: previous.Inspector
    loose: Loose | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            previous.Inspector.learn(sources, images, valid, seed),
            Loose.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.loose is None else self.loose.options(image, prior)["joint"]
        )
