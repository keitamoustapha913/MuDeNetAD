"""Learn normal straight edge profiles and recognize synthetic foreground bands."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def observe(im, target=None):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = min(h, w) / 128
    segments = cv.createLineSegmentDetector().detect(gray)[0]
    if segments is None:
        segments = np.empty((0, 4), "f")
    lines = segments.reshape(-1, 2, 2)
    delta = lines[:, 1] - lines[:, 0]
    length = np.linalg.norm(delta, axis=1)
    keep = length > 12 * scale
    if not keep.any():
        result = lines[keep], np.empty((0, 17, 32), "f")
        return result if target is None else (*result, np.empty((0, 17), "f"))
    lines = lines[keep]
    unit = delta[keep] / length[keep, None]
    perp = np.column_stack([-unit[:, 1], unit[:, 0]])
    xs = np.linspace(0.05, 0.95, 32, dtype="f")
    ys = np.arange(-8, 9, dtype="f") * scale / 2
    pts = (
        lines[:, None, None, 0, :]
        + delta[keep, None, None, :] * xs[None, None, :, None]
        + perp[:, None, None, :] * ys[None, :, None, None]
    )
    tiles = cv.remap(
        gray,
        pts.reshape(-1, 32, 2),
        None,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REFLECT,
    ).reshape(-1, 17, 32)
    result = lines, tiles.astype("f") / 255
    if target is None:
        return result
    support = cv.remap(target, pts.reshape(-1, 32, 2), None, cv.INTER_LINEAR).reshape(
        -1, 17, 32
    )
    return (*result, support.mean(-1))


def synthetic(x):
    n = len(x)
    width = torch.randint(2, 9, (n, 1, 1))
    direction = torch.randint(2, (n, 1, 1)) * 2 - 1
    pos = direction * torch.arange(-8, 9)[None, :, None]
    target = (pos > 0) & (pos <= width)
    level = torch.rand(n, 1, 1)
    slope = torch.rand(n, 1, 1) * 0.4 * torch.rand(n, 17, 1)
    overlay = (level + slope - 0.1).clamp(0, 1)
    alpha = torch.rand(n, 1, 1) * 0.6 + 0.4
    y = x + target * alpha * (overlay - x)
    return y, target.squeeze(-1).float()


def features(x):
    return torch.cat([x.mean(-1), x.std(-1), x.diff(dim=-1).abs().mean(-1)], -1)


@torch.random.fork_rng(devices=[])
def fit(bank, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(51, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 18)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(900):
        x = bank[torch.randint(len(bank), (128,))]
        fake, target = synthetic(x)
        normal, changed = net(features(torch.cat([x, fake]))).chunk(2)
        loss = (
            F.softplus(normal[:, 0]).mean()
            + F.softplus(-changed[:, 0]).mean()
            + F.binary_cross_entropy_with_logits(changed[:, 1:], target)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def outline(shape, line, band):
    mask = np.zeros(shape, "uint8")
    a, b = line
    dx, dy = (b - a) / np.linalg.norm(b - a)
    step = np.array([-dy, dx]) * min(shape) / 256
    for i in np.flatnonzero(band) - 8:
        points = np.array(
            [
                a + (i - 0.5) * step,
                b + (i - 0.5) * step,
                b + (i + 0.5) * step,
                a + (i + 0.5) * step,
            ]
        )
        cv.fillConvexPoly(mask, np.rint(points).astype("i"), 1)
    return mask.astype(bool)


class Streak:
    @torch.no_grad()
    def proposals(self, im):
        lines, tiles = observe(im)
        if not len(lines):
            return {}
        x = torch.from_numpy(tiles)
        lengths = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1) / min(im.shape[:2])
        out = {}
        pred = torch.stack([net(features(x)) for net in self.models]).mean(0).numpy()
        dist = (
            torch.cdist(features(x), self.bank)
            .topk(5, largest=False)
            .values.mean(1)
            .numpy()
        )
        for name, value in [("net", pred[:, 0]), ("distance", dist)]:
            for weighted in (False, True):
                v = value * np.sqrt(lengths) if weighted else value
                i = int(v.argmax())
                out[name + str(int(weighted))] = float(v[i]), lines[i], pred[i, 1:] > 0
        return out

    @classmethod
    def learn(cls, train, valid, seeds=(42, 7)):
        obj = cls()
        x = torch.from_numpy(np.concatenate([observe(im)[1] for im in train]))
        if len(x) < 5:
            return None
        obj.models = [fit(x, seed) for seed in seeds]
        obj.bank = features(x)
        obj.limits = {}
        for im in valid:
            for key, (v, _, _) in obj.proposals(im).items():
                obj.limits[key] = max(obj.limits.get(key, 0), v)
        return obj

    def options(self, im):
        for key, (v, line, band) in self.proposals(im).items():
            if v > self.limits.get(key, np.inf) and band.any():
                yield key, outline(im.shape[:2], line, band)
