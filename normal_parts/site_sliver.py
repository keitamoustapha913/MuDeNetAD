"""Learn localized changes at the exposed end of a variable material region."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .data import pose, translate


def window(obj):
    # Orient the long axis vertically with more free space before the first row.
    x, y, w, h = cv.boundingRect(obj.outer.astype("B"))
    turn = int(w > h)
    outer = np.rot90(obj.outer, turn)
    x, y, w, h = cv.boundingRect(outer.astype("B"))
    if y < len(outer) - y - h:
        turn += 2
        outer = np.rot90(obj.outer, turn)
        x, y, w, h = cv.boundingRect(outer.astype("B"))
    if w < 48 or h < 2 * w or y < w // 2:
        return None
    top = max(0, y - w)
    width = np.median(outer[y : y + w // 4].sum(1))
    if width < w / 4:
        return None
    return turn, (slice(top, y + w), slice(x, x + w)), width


def resize(x):
    return cv.resize(x, None, fx=1 / 3, fy=1 / 3, interpolation=cv.INTER_AREA)


def features(patch, mu, sd):
    delta = patch - mu
    z = delta / (sd + 6)
    return resize(np.dstack([delta / 64, z / 4, np.linalg.norm(z, axis=2) / 6]))


def synth(a, mu, sd, rng):
    h, w = a.shape[:2]
    q = np.zeros((h, w), "f")
    center = (int(rng.uniform(0.25, 0.75) * w), int(rng.uniform(0.2, 0.8) * h))
    axes = (int(rng.uniform(0.04, 0.25) * w), int(rng.uniform(0.07, 0.37) * h))
    cv.ellipse(q, center, axes, rng.uniform(-35, 35), 0, 360, 1, -1)
    alpha = cv.GaussianBlur(q, (9, 9), 2)[..., None]
    color = rng.uniform(-50, 50, 3) + rng.uniform(25, 160)
    noise = rng.normal(0, 20, (h, w, 1))
    p = (a + alpha * (color + noise)).clip(0, 255).astype("f")
    return features(p, mu, sd), resize(q)


def fit(images, labels, means, scales, seed):
    rng = np.random.default_rng(seed)
    data = [
        synth(a, means[i], scales[i], rng) for a, i in zip(images, labels, strict=True)
    ]
    x, y = [torch.from_numpy(np.stack(arr)) for arr in zip(*data, strict=True)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(7, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 12, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(12, 8, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, 1, 1),
        ).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(220):
            idx = torch.randint(len(y), (8,))
            logits = net(x[idx].permute(0, 3, 1, 2))[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, y[idx], pos_weight=torch.tensor(2.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def score(patch, mu, sd):
    return cv.blur(np.linalg.norm((patch - mu) / (sd + 6), axis=2), (7, 7))


@dataclass
class Sliver:
    obj: object
    region: tuple
    means: np.ndarray
    scales: np.ndarray
    net: object
    limit: float
    names = ("sliver_residual", "sliver_neural", "sliver_extent")

    def crop(self, z):
        turn, box, _ = self.region
        label = np.linalg.norm(
            self.obj.centers - z[self.obj.core].mean(0), axis=1
        ).argmin()
        return np.rot90(z, turn)[box], self.means[label], self.scales[label]

    @classmethod
    def learn(cls, inner, train, val, seed):
        if inner is None or not len(val):
            return None
        obj = inner.obj
        region = window(obj)
        if region is None:
            return None
        turn, box, _ = region
        labels = np.linalg.norm(obj.colors[:, None] - obj.centers, axis=-1).argmin(1)
        if len(labels) != len(train) or len(np.unique(labels)) != len(obj.centers):
            return None

        def align(im):
            return translate(im, pose(im, obj.template))

        images = np.stack([np.rot90(align(im), turn)[box] for im in train])
        groups = [images[labels == i] for i in range(len(obj.centers))]
        means = np.stack([group.mean(0, dtype="f") for group in groups])
        scales = np.stack([group.std(0, dtype="f") for group in groups])
        net = fit(images, labels, means, scales, seed)
        self = cls(obj, region, means, scales, net, 0.0)
        self.limit = max(score(*self.crop(align(im))).max() for im in val)
        return self

    @torch.no_grad()
    def options(self, im, prior):
        keep = [prior] * len(self.names)
        turn, box, width = self.region
        shift = pose(im, self.obj.template)
        z = translate(im, shift)
        p, mu, sd = self.crop(z)
        a = score(p, mu, sd)
        if a.max() <= self.limit:
            return keep
        # Synthetic occlusions brighten most of the changed area.
        high = a > 4
        if not high.any() or np.median((p - mu).mean(2)[high]) <= 0:
            return keep
        extent = cv.blur((a > 4).astype("f"), (1, 7)).sum(1).max()
        old = np.rot90(translate(prior.astype("B"), shift), turn)
        if old.sum() > old[box].sum() * 1.1 or extent > 1.5 * width:
            return keep
        if extent > 0.9 * width and a.max() < 2 * self.limit:
            return keep
        pred = (
            self.net(torch.from_numpy(features(p, mu, sd))[None].permute(0, 3, 1, 2))[
                0, 0
            ]
            .sigmoid()
            .numpy()
        )
        prob = cv.resize(pred, a.shape[::-1])
        out = []
        for mask in (a > 3, prob > 0.5, prob > 0.2):
            _, ids = cv.connectedComponents(mask.astype("B"))
            active = np.unique(ids[a > self.limit / 2])
            local = np.isin(ids, active[active > 0])
            aligned = np.zeros_like(old)
            aligned[box] = local
            result = translate(np.rot90(aligned, -turn), -np.array(shift)) > 0
            out.append(result if result.any() else prior)
        return out
