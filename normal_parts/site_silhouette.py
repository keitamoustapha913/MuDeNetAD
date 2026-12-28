"""Learn missing material from the exterior profiles of normal products."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def gray(im):
    return cv.cvtColor(im, cv.COLOR_BGR2GRAY)


def depth(im, cut):
    mask = gray(im) > cut
    return tuple(
        np.where(m.any(0), m.argmax(0), m.shape[0])
        for m in (mask, mask[::-1], mask.T, mask.T[::-1])
    )


def sections(x, depth_limit):
    a, b = np.percentile(x, [5, 95], axis=0)
    ok = (a > 0) & (b - a < 10) & (b < depth_limit / 4)
    ends = np.flatnonzero(np.diff(np.r_[False, ok, False])).reshape(-1, 2)
    return [(int(i), int(j)) for i, j in ends if j - i >= 80]


def learn(ims):
    med = np.median([gray(im) for im in ims[::12]], 0)
    cut = np.mean(np.percentile(med, [5, 95]))
    sides = [np.stack(v) for v in zip(*(depth(im, cut) for im in ims))]
    return cut, sides, [sections(v, med.shape[i // 2]) for i, v in enumerate(sides)]


def intervals(state):
    _, sides, parts = state
    for i, ranges in enumerate(parts):
        for a, b in ranges:
            normal = sides[i][:, a:b]
            ref = np.median(normal, axis=0)
            yield i, a, b, ref


def residual(x, ref):
    y = x - ref
    return y - np.median(y, axis=-1, keepdims=True)


def samples(state, images):
    sides = [np.stack(v) for v in zip(*(depth(im, state[0]) for im in images))]
    return [residual(sides[i][:, a:b], ref) for i, a, b, ref in intervals(state)]


def fit(groups, seed, steps=250):
    rng = np.random.default_rng(seed)
    tiles = []
    for series in groups:
        for x in series:
            ids = rng.integers(len(x), size=384)
            starts = rng.integers(x.shape[1] - 79, size=len(ids))
            tiles.extend(x[ids[:, None], starts[:, None] + np.arange(80)])
    clean = np.stack(tiles).astype("f")
    n = len(clean)
    x = np.arange(80)
    mid = rng.uniform(0, 80, (n, 1))
    width = rng.uniform(6, 70, (n, 1))
    slope = rng.uniform(0.05, 1, (n, 1))
    d = np.maximum(
        0,
        1 - np.maximum((x - mid) / (width * slope), (mid - x) / (width * (1 - slope))),
    )
    cut = np.minimum(1, d * rng.uniform(1, 6, (n, 1))) * rng.uniform(3, 20, (n, 1))
    cut[rng.random(n) < 0.4] = 0
    obs = torch.from_numpy((clean + cut).astype("f"))[:, None]
    target = torch.from_numpy(cut.astype("f"))[:, None]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv1d(1, 12, 7, padding=3),
            nn.SiLU(),
            nn.Conv1d(12, 12, 7, padding=6, dilation=2),
            nn.SiLU(),
            nn.Conv1d(12, 8, 7, padding=12, dilation=4),
            nn.SiLU(),
            nn.Conv1d(8, 1, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            ids = torch.randint(n, (64,))
            z = net(obs[ids])
            loss = nn.functional.smooth_l1_loss(z, target[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def infer(net, x):
    return net(torch.tensor(x, dtype=torch.float32)[:, None])[:, 0].numpy()


def paint(shape, i, a, line, d):
    z = np.zeros(shape, bool)
    w = (z, z[::-1], z.T, z.T[::-1])[i]
    peak = d.argmax()
    lo = np.flatnonzero(d[:peak] < 0.5)
    hi = np.flatnonzero(d[peak:] < 0.5)
    begin = lo[-1] + 1 if len(lo) else 0
    end = peak + hi[0] if len(hi) else len(d)
    for j in range(begin, end):
        w[max(0, line[j] - round(d[j])) : line[j], j + a] = True
    return z


def score(values):
    return cv.blur(values, (7, 1)).max()


def expand(mask):
    return (
        cv.dilate(mask.astype("B"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3)))
        > 0
    )


def training(state):
    return [residual(state[1][i][:, a:b], ref) for i, a, b, ref in intervals(state)]


@dataclass
class Silhouette:
    cut: float
    profiles: list
    net: nn.Module
    raw_limit: float
    limit: float

    @classmethod
    def calibrate(cls, state, net, healthy):
        return cls(
            state[0],
            list(intervals(state)),
            net,
            max(score(x) for x in healthy),
            max(score(infer(net, x)) for x in healthy),
        )

    def options(self, im):
        sides = depth(im, self.cut)
        masks = {
            name: np.zeros(im.shape[:2], bool)
            for name in ("raw", "network", "combined", "learned")
        }
        for i, a, b, ref in self.profiles:
            line = sides[i][a:b]
            x = residual(line, ref)[None]
            y = infer(self.net, x)
            passed = score(x) > self.raw_limit
            if passed:
                raw = paint(im.shape[:2], i, a, line, x[0])
                if raw.any() and np.median(gray(im)[raw]) < self.cut / 2:
                    masks["raw"] |= expand(raw)
            if score(y) <= self.limit:
                continue
            mask = paint(im.shape[:2], i, a, line, y[0])
            masks["network"] |= expand(mask)
            if not passed or not mask.any():
                continue
            masks["combined"] |= expand(mask)
            # A dark occluder can interrupt the boundary without exposing background.
            if np.median(gray(im)[mask]) < self.cut / 2:
                masks["learned"] |= expand(mask)
        return masks

    def refine(self, im, prior):
        mask = self.options(im)["learned"]
        return (
            mask
            if mask.any() and (not prior.any() or mask.sum() < prior.sum())
            else prior
        )


def references(collections):
    """Discover eligible profiles without product names or defect labels."""
    result = {}
    for key, train, val in collections:
        state = learn(train)
        series = training(state)
        result[key] = (state, series, samples(state, val) if series else [])
    return result


def shared(groups, seed):
    """Fit one network and calibrate it on pooled healthy profiles at a common resolution."""
    sets = [series for _, series, _ in groups.values() if series]
    if not sets:
        return dict.fromkeys(groups)
    net = fit(sets, seed)
    healthy = [x for _, series, val in groups.values() for x in series + val]
    return {
        key: Silhouette.calibrate(state, net, healthy) if series else None
        for key, (state, series, _) in groups.items()
    }
