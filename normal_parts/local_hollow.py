"""Recognize isolated depressions from radial changes in appearance anywhere in a view."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .rim import segment
from .spot_context import synthesize


def minima(im):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    contrast = cv.blur(gray, (29, 29)) - cv.GaussianBlur(gray, (9, 9), 2)
    y, x = np.where(
        (contrast > 6) & (contrast == cv.dilate(contrast, np.ones((17, 17), "uint8")))
    )
    return np.column_stack((y, x))


def offsets():
    angles = np.arange(24) * np.pi / 12
    return np.rint(
        np.array([2, 5, 8, 12, 17, 20])[:, None, None]
        * np.stack((np.sin(angles), np.cos(angles)), 1)
    ).astype(int)


RINGS = offsets()


def describe(samples):
    u = samples.astype("f")
    means = u.mean(2)
    spread = u.std(2)
    angular = np.abs(u - np.roll(u, 1, axis=2)).mean(2)
    radial = np.diff(u, axis=1)
    return np.concatenate(
        [
            a.reshape(len(u), -1)
            for a in (
                means / 128 - 1,
                spread / 32,
                angular / 16,
                radial.mean(2) / 24,
                radial.std(2) / 24,
            )
        ],
        1,
    )


def features(im):
    points = minima(im)
    if not len(points):
        return points, np.empty((0, 84), "f")
    y, x = (points[:, None, None, :] + RINGS).transpose(3, 0, 1, 2)
    return points, describe(im[y.clip(0, len(im) - 1), x.clip(0, im.shape[1] - 1)])


def positive(train, seed, n=7000, align=True):
    rng = np.random.default_rng(seed)
    crops = np.stack(
        [
            train[i, y : y + 41, x : x + 41]
            for i, y, x in rng.integers(
                [len(train), train.shape[1] - 40, train.shape[2] - 40], size=(n, 3)
            )
        ]
    )
    edited = synthesize(crops, seed)
    if align:
        selected = []
        for im in edited:
            points = minima(im)
            if len(points):
                point = points[np.linalg.norm(points - 20, axis=1).argmin()]
                if np.linalg.norm(point - 20) <= 6:
                    y, x = (RINGS + point).clip(0, 40).transpose(2, 0, 1)
                    selected.append(im[y, x])
        if not selected:
            return np.empty((0, 84), "f")
        return describe(np.stack(selected))
    y, x = (RINGS + 20).transpose(2, 0, 1)
    return describe(edited[:, y, x])


def fit(clean, changed, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.from_numpy(np.concatenate([clean, changed]))
        net = nn.Sequential(
            nn.Linear(x.shape[1], 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(1200):
            idx = torch.cat(
                [
                    torch.randint(len(clean), (1024,)),
                    torch.randint(len(changed), (128,)) + len(clean),
                ]
            )
            z = net(x[idx]).flatten()
            loss = (
                nn.functional.softplus(z[:1024]).topk(128).values.mean()
                + nn.functional.softplus(-z[1024:]).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def scores(net, f):
    return net(torch.from_numpy(f)).numpy().ravel()


@dataclass
class Hollow:
    models: list
    limits: dict

    @classmethod
    def learn(cls, train, val, seeds=(42, 7, 13, 31), align=True):
        clean = np.concatenate([features(im)[1] for im in train])
        if not len(clean):
            return cls([], {})
        models = []
        for s in seeds:
            changed = positive(train, s, align=align)
            if not len(changed):
                return cls([], {})
            models.append(fit(clean, changed, s))
        held = np.concatenate([features(im)[1] for im in val])
        limits = {
            k: [float(scores(m, bank).max(initial=-1e6)) for m in models]
            for k, bank in [("train", clean), ("held", held)]
        }
        return cls(models, limits)

    def proposals(self, im):
        pts, f = features(im)
        if not len(pts) or not self.models:
            return {}
        z = np.stack([scores(m, f) for m in self.models])
        out = {}
        for name, cut in [
            ("held", self.limits["held"]),
            ("full", np.maximum(self.limits["train"], self.limits["held"])),
        ]:
            margin = (z - np.asarray(cut)[:, None]).min(0)
            i = margin.argmax()
            if margin[i] > 0:
                out[name] = pts[i]
        return out

    def masks(self, im):
        result = {}
        for name, pt in self.proposals(im).items():
            area, mask = segment(im, pt[::-1], 16)
            result[name] = mask
            result[name + "_disk"] = area
            result[name + "_margin"] = (
                cv.dilate(
                    mask.astype("uint8"),
                    cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9)),
                ).astype(bool)
                & area
            )
        return result
