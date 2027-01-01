"""Discover moving repeated patches and learn a dense detector from healthy sets."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .shared_seams import RelationalInspector


def thumb(im):
    return cv.resize(
        cv.cvtColor(im, cv.COLOR_BGR2GRAY), (160, 110), interpolation=cv.INTER_AREA
    )


def candidates(im):
    """Propose contrasting patches that survive averaging over quarter turns."""
    f = im.astype("f")
    for r in (4, 6, 8, 11):
        k = 2 * r + 1
        patches = np.lib.stride_tricks.sliding_window_view(f, (k, k))[::2, ::2]
        avg = (patches + patches[..., ::-1, ::-1]) / 2
        avg = (avg + avg.swapaxes(-1, -2)[..., ::-1, :]) / 2
        v = avg.std((-1, -2)) ** 2 / (1 + patches.std((-1, -2)))
        y, x = np.where(cv.dilate(v, np.ones((r, r), "B")) == v)
        for i in v[y, x].argsort()[::-1][:6]:
            yield avg[y[i], x[i]].astype("B")


def peak(im, tmpl):
    r = len(tmpl) // 2
    m = cv.matchTemplate(im, tmpl, cv.TM_CCOEFF_NORMED)
    y, x = np.where(m == cv.dilate(m, np.ones(tmpl.shape, "B")))
    ids = m[y, x].argsort()[::-1][:8]
    return m[y, x][ids], np.stack((y[ids], x[ids]), 1) + r


def assess(ims, t):
    a, b = zip(*(peak(im, t) for im in ims))
    k = min(map(len, a))
    s = np.stack([x[:k] for x in a])
    coords = np.stack([x[:k] for x in b])
    return s, coords


def pick(ims):
    """Seek a drop after the same rank across photos, excluding fixed motifs."""
    best = None
    for im in ims[:2]:
        for t in candidates(im):
            s, c = assess(ims[:20], t)
            delta = s[:, :-1] - s[:, 1:]
            for n in range(2, min(8, s.shape[1])):
                centers = c[:, :n]
                ds = np.linalg.norm(
                    centers[:, None, :, None] - centers[None, :, None, :], axis=-1
                ).min(-1)
                if np.median(ds) < len(t) * 0.5:
                    continue
                score = np.median(delta[:, n - 1])
                if best is None or score > best[0]:
                    best = score, t, n
    return best


def crops(ims, coordinates, r):
    return (
        torch.tensor(
            np.stack(
                [
                    [im[y - r : y + r + 1, x - r : x + r + 1] for y, x in cc]
                    for im, cc in zip(ims, coordinates, strict=True)
                ]
            ),
            dtype=torch.float32,
        )
        / 255
    )


def dense(net, ims, t):
    """Apply the patch classifier at every position using its two linear layers."""
    out = []
    r = len(t) // 2
    with torch.no_grad():
        for i in range(0, len(ims), 8):
            x = (
                torch.tensor(np.stack(ims[i : i + 8]), dtype=torch.float32)[:, None]
                / 255
            )
            a = F.conv2d(x, net[1].weight.view(-1, 1, len(t), len(t)), net[1].bias)
            z = F.conv2d(net[2](a), net[3].weight.view(1, -1, 1, 1), net[3].bias)
            for m in z[:, 0].numpy():
                yy, xx = np.where(m == cv.dilate(m, np.ones(t.shape, "B")))
                ids = m[yy, xx].argsort()[::-1][:8]
                out.append((m[yy, xx][ids], np.stack((yy[ids], xx[ids]), 1) + r))
    k = min(len(scores) for scores, _ in out)
    return tuple(np.stack([v[:k] for v in group]) for group in zip(*out))


@torch.random.fork_rng(devices=[])
def train_detector(ims, t, n, seed, rounds=3):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Flatten(), nn.Linear(t.size, 48), nn.SiLU(), nn.Linear(48, 1)
    )
    x = crops(ims, [peak(im, t)[1] for im in ims], len(t) // 2)
    for j in range(rounds + 1):
        if j == 0:
            opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        if j == 1:
            opt = torch.optim.AdamW(net.parameters(), lr=0.002)
        if j:
            _, c = dense(net, ims, t)
            if c.shape[1] < x.shape[1]:
                break
            x = torch.cat([crops(ims, c, len(t) // 2), x], 0)
        labels = (torch.arange(x.shape[1]) < n).float().repeat(len(x), 1).flatten()
        for i in range(70 if j else 180):
            y = torch.rot90(x.flatten(0, 1), i % 4, (-2, -1))
            loss = F.binary_cross_entropy_with_logits(net(y).flatten(), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@dataclass
class Moving:
    template: np.ndarray
    count: int
    net: nn.Module | None
    floor: float
    area: np.ndarray

    @classmethod
    def learn(cls, train, valid, seed, mode="dense"):
        if mode not in ("template", "initial", "dense"):
            raise ValueError(mode)
        if len(train) < 20 or not len(valid):
            return None
        ims = list(map(thumb, train))
        result = pick(ims)
        if result is None or result[0] < 0.1:
            return None
        _, t, n = result
        refs = ims + list(map(thumb, valid))
        if any(len(peak(im, t)[0]) < 8 for im in refs):
            return None
        if mode == "template":
            net = None
            scores, centers = map(np.stack, zip(*(peak(im, t) for im in refs)))
        else:
            net = train_detector(ims, t, n, seed, rounds=3 if mode == "dense" else 0)
            scores, centers = dense(net, refs, t)
        if scores.shape[1] < n:
            return None
        floor = float(scores[:, n - 1].min())
        area = np.zeros(ims[0].shape, "B")
        hull = cv.convexHull(centers[:, :n, ::-1].reshape(-1, 2).astype("int32"))
        cv.fillConvexPoly(area, hull, 1)
        area = cv.dilate(area, np.ones(t.shape, "B"))
        return cls(t, n, net, floor, area)

    def predict(self, image):
        im = thumb(image)
        if self.net is None:
            scores = peak(im, self.template)[0]
        else:
            scores = dense(self.net, [im], self.template)[0][0]
        if len(scores) < self.count or scores[self.count - 1] >= self.floor:
            return np.zeros(image.shape[:2], bool)
        return (
            cv.resize(self.area, image.shape[1::-1], interpolation=cv.INTER_NEAREST) > 0
        )


@dataclass
class AdaptiveInspector:
    base: RelationalInspector
    moving: Moving | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            RelationalInspector.learn(sources, images, valid, seed),
            Moving.learn(images, valid, seed),
        )

    def predict(self, image):
        mask = self.base.predict(image)
        return mask if self.moving is None else mask | self.moving.predict(image)
