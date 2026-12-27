"""Learn unexpected material at aligned support boundaries from healthy patch exchanges."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_tab import Bridge, align, batch, channel, grow, slices


def features(im):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    a = cv.blur(g, (7, 7))
    b = cv.blur(g * g, (7, 7))
    return np.stack(
        [
            a,
            np.sqrt(np.maximum(b - a * a, 0)),
            channel(im) * 255,
            cv.erode(g, np.ones((7, 7), "B")),
            cv.dilate(g, np.ones((7, 7), "B")),
        ]
    )[:, ::3, ::3]


def patch(groups, prior, rng):
    j = int(rng.integers(len(groups)))
    group = groups[j]
    a, b = prior[j]
    y, x = rng.integers(np.array(a.shape[1:]) - 24)
    reg = np.s_[:, y : y + 24, x : x + 24]
    mu = a[reg]
    sd = b[reg]
    p = group[rng.integers(len(group))][reg].copy()
    label = np.zeros((24, 24), "f")
    if rng.random() < 0.75:
        center = tuple(map(int, rng.integers(24, size=2)))
        axes = tuple(map(int, rng.integers(2, 10, size=2)))
        cv.ellipse(label, center, axes, rng.uniform(0, 180), 0, 360, 1, -1)
        weight = cv.GaussianBlur(label, (5, 5), 0.8) * rng.uniform(0.5, 1)
        v, u = rng.integers(np.array(a.shape[1:]) - 24)
        source = group[rng.integers(len(group)), :, v : v + 24, u : u + 24]
        p += (source - p) * weight
        label *= np.maximum((p - mu)[2], (p - mu)[3]) > 10
    return np.concatenate([(p - mu) / sd, mu / 128 - 1, sd / 32]), label


def fit(groups, prior, seed, steps=400):
    rng = np.random.default_rng(seed)
    pairs = [patch(groups, prior, rng) for _ in range(3000)]
    x, y = [torch.from_numpy(np.stack(arr)) for arr in zip(*pairs)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        layers = []
        for i, d in enumerate([1, 1, 2, 1]):
            layers.extend(
                [
                    nn.Conv2d(
                        15 if i == 0 else 12, 12, 3, dilation=d, padding=d, bias=False
                    ),
                    nn.BatchNorm2d(12),
                    nn.SiLU(),
                ]
            )
        net = nn.Sequential(*layers, nn.Conv2d(12, 1, 1)).to(
            memory_format=torch.channels_last
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            k = torch.randint(len(y), (16,))
            z = net(x[k].contiguous(memory_format=torch.channels_last))[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(z, y[k])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def maps(net, p, prior):
    a, b = prior
    z = (p - a) / b
    x = np.concatenate([z, a / 128 - 1, b / 32])
    pred = net(torch.from_numpy(x)[None])[0, 0].numpy()
    return z, pred


def wide(im, m, t, shape, pad=32):
    mat = np.float32(m @ np.vstack([t, [0, 0, 1]]))
    mat[:, 2] -= mat[:, :2] @ np.array([pad, pad])
    return cv.warpAffine(
        im,
        mat,
        (shape[1] + 2 * pad, shape[0] + 2 * pad),
        flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR,
    ), mat


def regions(model, refs, im):
    for j, m, patch0 in slices(model, im):
        _, t = align(patch0, refs[j])
        area, mat = wide(im, m, t, patch0.shape)
        mat[:, :2] *= 3
        yield j, features(area), mat


def scores(net, p, prior):
    z, l = maps(net, p, prior)
    return (z[2], z[3], l), np.stack(
        [cv.blur(z[2], (3, 3)), cv.blur(z[3], (7, 7)), cv.blur(l, (3, 3))]
    )


@dataclass
class Material:
    model: Bridge
    refs: dict
    priors: dict
    net: nn.Module
    limits: np.ndarray

    @classmethod
    def learn(cls, train, val, seed):
        model = Bridge.learn(train, val, seed)
        if model is None:
            return None
        groups = {j: [] for j in np.argsort(-model.heights)}
        for image in train:
            for j, _, part in slices(model, model.orient(image)):
                groups[j].append(part)
        if any(len(g) < 2 for g in groups.values()):
            return None
        refs = {j: batch(g)[0] for j, g in groups.items()}
        bank = {j: [] for j in groups}
        for image in train:
            for j, p, _ in regions(model, refs, model.orient(image)):
                bank[j].append(p)
        bank = {j: np.stack(a) for j, a in bank.items()}
        if any(min(a.shape[-2:]) <= 24 for a in bank.values()):
            return None
        priors = {j: (a.mean(0), a.std(0) + 6) for j, a in bank.items()}
        net = fit(list(bank.values()), list(priors.values()), seed)
        limits = np.full(3, -np.inf)
        for j, items in bank.items():
            for p in items:
                limits = np.maximum(limits, scores(net, p, priors[j])[1].max((1, 2)))
        for image in val:
            for j, p, _ in regions(model, refs, model.orient(image)):
                limits = np.maximum(limits, scores(net, p, priors[j])[1].max((1, 2)))
        return cls(model, refs, priors, net, limits)

    def options(self, image):
        im = self.model.orient(image)
        masks = {
            tag: np.zeros(im.shape[:2], bool)
            for tag in ("statistical", "strict", "learned")
        }
        for j, p, mat in regions(self.model, self.refs, im):
            maps0, heat = scores(self.net, p, self.priors[j])
            for tag, index, cut in [
                ("statistical", 0, 1),
                ("statistical", 1, 1),
                ("strict", 2, 0),
                ("learned", 2, -1),
            ]:
                score = heat[index]
                peak = np.unravel_index(score.argmax(), score.shape)
                if score[peak] <= self.limits[index]:
                    continue
                mask = grow(maps0[index] > cut, peak, 0)
                masks[tag] |= (
                    cv.warpAffine(np.float32(mask), mat, im.shape[1::-1]) > 0.5
                )
        return {tag: mask.T if self.model.axis else mask for tag, mask in masks.items()}

    def refine(self, image, prior):
        return prior if prior.any() else self.options(image)["learned"]
