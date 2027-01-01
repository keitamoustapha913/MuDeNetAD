"""Learn fine color-change masks across products using healthy color support."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch import nn

from . import shared_atlas as at
from . import shared_tally as tally


def colors(im):
    a = (im >> 2).astype("i")
    return (a[..., 0] * 64 + a[..., 1]) * 64 + a[..., 2]


def palette(images):
    count = sum(np.bincount(colors(im).ravel(), minlength=64**3) for im in images)
    return np.stack(
        [
            distance_transform_edt(count.reshape(64, 64, 64) < n).astype("f").ravel()
            for n in (1, 10, 100)
        ]
    )


def evidence(ref, im):
    return cv.blur(ref[0, colors(im)], (3, 3))


def features(ref, im):
    a = im.astype("f")
    gap = np.log1p(ref[:, colors(im)])
    residual = [(a - cv.blur(a, (w, w))).transpose(2, 0, 1) / 64 for w in (3, 11)]
    return np.concatenate([gap, *residual])


def simulate(tile, rng):
    h, w = tile.shape[:2]
    mask = np.zeros((h, w), "B")
    if rng.random() < 0.25:
        return tile, mask
    center = tuple(map(int, rng.integers(6, w - 6, 2)))
    axes = tuple(map(int, rng.integers(2, 17, 2)))
    cv.ellipse(mask, center, axes, float(rng.uniform(0, 180)), 0, 360, 1, -1)
    alpha = cv.GaussianBlur(mask.astype("f"), (7, 7), rng.uniform(0.4, 1.5))[..., None]
    pigment = rng.uniform(0, 255, 3)
    opacity = rng.uniform(0.15, 1)
    edited = tile + alpha * opacity * (pigment - tile)
    return np.clip(edited, 0, 255).astype("B"), mask


def sample(images, seed):
    ref = palette(images[:48])
    rng = np.random.default_rng(seed)
    rows = []
    for im in images[48:]:
        for _ in range(4):
            y, x = rng.integers(np.array(im.shape[:2]) - 47)
            crop, mask = simulate(im[y : y + 48, x : x + 48], rng)
            rows.append((features(ref, crop), mask))
    return [
        torch.tensor(np.stack(a), dtype=torch.float32) for a in zip(*rows, strict=True)
    ]


@torch.random.fork_rng(devices=[])
def train(sources, seed, steps=300):
    torch.manual_seed(seed)
    x, y = [torch.cat(items) for items in zip(*sources, strict=True)]
    net = nn.Sequential(
        nn.Conv2d(9, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        idx = torch.randint(len(y), (12,))
        pred = net(x[idx])[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(pred, y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@dataclass
class Detail:
    ref: np.ndarray
    limit: float
    net: nn.Module

    @classmethod
    def learn(cls, examples, images, valid, seed):
        ref = palette(images)
        limit = max(float(evidence(ref, im).max()) for im in valid)
        return cls(ref, limit, train(examples, seed))

    @torch.no_grad()
    def options(self, image):
        strength = evidence(self.ref, image)
        seeds = strength > self.limit
        if not seeds.any():
            return
        yield "raw", strength > self.limit * 0.7
        x = torch.from_numpy(features(self.ref, image))[None]
        p = self.net(x)[0, 0].numpy()
        mask = p > 0
        _, cc = cv.connectedComponents(mask.astype("B"))
        active = np.unique(cc[seeds & mask])
        if len(active):
            yield "network", np.isin(cc, active)


@dataclass
class Inspector:
    prior: tally.Composition
    model: Detail

    @classmethod
    def learn(cls, sources, images, valid, seed):
        def grid(ims):
            return torch.from_numpy(np.stack([at.patches(im) for im in ims]))

        prior = tally.Composition.learn(
            [grid(ims) for ims in sources], grid(images), grid(valid), seed
        )
        return cls(
            prior,
            Detail.learn([sample(ims, seed) for ims in sources], images, valid, seed),
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        return prior | dict(self.model.options(image)).get("network", False)
