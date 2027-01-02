"""Estimate how far the narrow material normally extends into either part."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_thick_parts import measure


@dataclass
class Tip:
    start: float
    offset: float
    sign: int
    support: np.ndarray


def narrow_start(distances, step):
    lo = int(np.ceil(2.1 * step))
    counts = np.bincount(np.rint(distances).astype(int) + lo)
    last = np.flatnonzero(counts > 0.6 * step).max(initial=-1)
    thin = np.flatnonzero((counts >= 2) & (np.arange(len(counts)) > last))
    return None if not len(thin) else int(thin[0] - lo)


def tips(im, p, step, cut):
    if isinstance(p, int) or p.span < 7 * step or not p.path.any():
        return None
    bgr = cv.resize(im, p.along.shape[::-1], interpolation=cv.INTER_AREA).astype("f")
    color = np.median(bgr[p.path], axis=0)
    if not color.max():
        return None
    target = color * bgr.max(2)[:, :, None] / color.max()
    matching = (np.linalg.norm(bgr - target, axis=-1) < 0.35 * cut) & (
        np.ptp(bgr, axis=2) > 0.5 * cut
    )
    out = []
    for sign in (-1, 1):
        d = p.span / 2 - sign * p.along
        mask = matching & (d > -2.1 * step) & (d < 3.2 * step)
        _, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype("B"))
        inner = mask & (d > 2.25 * step) & (d < 3.05 * step)
        ids = np.unique(labels[inner])
        if not len(ids):
            return None
        keep = labels == ids[stats[ids, 4].argmax()]
        start = narrow_start(d[keep], step)
        if start is None:
            return None
        out.append(Tip(start, float(np.median(p.across[inner & keep])), sign, keep))
    return out


def descriptor(p, ends):
    return np.array(
        [
            [*p.color, p.widths[j], p.depth, abs(t.offset), ends[1 - j].start]
            for j, t in enumerate(ends)
        ],
        dtype="f",
    )


def starts(ends):
    return np.array([t.start for t in ends])


@torch.random.fork_rng(devices=[])
def learn(records, seed, shuffle=False):
    torch.manual_seed(seed)
    x = torch.from_numpy(np.concatenate([descriptor(p, t) for p, t in records]))
    y = torch.tensor(
        np.concatenate([starts(t) for _, t in records]), dtype=torch.float32
    )
    mean = x.mean(0)
    scale = x.std(0).clamp_min(0.01)
    z = (x - mean) / scale
    net = nn.Sequential(nn.Linear(7, 24), nn.SiLU(), nn.Linear(24, 1))
    if shuffle:
        y = y[torch.randperm(len(y))]
    opt = torch.optim.AdamW(net.parameters(), lr=0.025)
    for _ in range(400):
        loss = (net(z).flatten() + y.mean() - y).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(p, t):
        features = (torch.from_numpy(descriptor(p, t)) - mean) / scale
        return net(features).flatten().numpy() + y.mean().item()

    return predict


def comparison(im, p, tip, step):
    # Compare the attached site with the other sites on the very same part.
    n = round(p.widths[0 if tip.sign < 0 else 1] / step)
    if n < 2:
        return None
    sites = (np.arange(n) - (n - 1) / 2) * step
    index = abs(sites - tip.offset).argmin()
    u, v = p.along[0, 1] - p.along[0, 0], p.along[1, 0] - p.along[0, 0]
    yy, xx = np.mgrid[-step // 2 + 1 : step // 2 + 1, -2 * step : step]
    coords = []
    for site in sites:
        a = (p.span / 2 - xx) * tip.sign - p.along[0, 0]
        b = yy + site - p.across[0, 0]
        coords.append(np.stack([u * a - v * b, v * a + u * b], -1))
    small = cv.resize(im, p.along.shape[::-1], interpolation=cv.INTER_AREA)
    views = np.stack(
        [
            cv.remap(small, c.astype("f"), None, cv.INTER_LINEAR).astype("f")
            for c in coords
        ]
    )
    return np.linalg.norm(views[index] - np.delete(views, index, 0).mean(0), axis=-1)


def window(differences, step):
    contrast = np.median(differences, axis=0)
    # Exclude the open space past the component center.
    contrast[:, 2 * step :] = 0
    peak = contrast.max()
    if not peak:
        return np.zeros_like(contrast, bool)
    response = contrast > 0.65 * peak
    _, labels, stats, _ = cv.connectedComponentsWithStats(response.astype("B"))
    return labels == 1 + stats[1:, 4].argmax()


def paint(p, ends, idx, expected, step, terminal, follow=False):
    tip = ends[idx]
    other = ends[1 - idx]
    d = p.span / 2 - tip.sign * p.along
    n = round(p.widths[idx] / step)
    sites = (np.arange(n) - (n - 1) / 2) * step
    pos = sites[abs(sites - other.offset).argmin()]
    edge = max(tip.start, expected) + step / 2
    fraction = np.clip((d - expected) / max(edge - expected, 1), 0, 1)
    center = pos + (tip.offset - pos) * fraction
    visible = (
        (d >= min(tip.start, expected) - 2)
        & (d <= edge)
        & (abs(p.across - center) <= step * 0.3)
    )
    if follow and tip.start < expected:
        # Keep the actual trajectory if a tip runs past the expected contact.
        reach = expected + 1.5 * step
        visible = tip.support & (d <= reach)
        fraction = np.clip((d - expected) / (reach - expected), 0, 1)
        line = pos + (tip.offset - pos) * fraction
        visible |= (
            (d >= expected - step * 0.3)
            & (d <= reach)
            & (abs(p.across - line) <= step * 0.3)
        )
    y, x = np.where(terminal)
    if len(x):
        visible |= (
            (d >= x.min() - 2 * step)
            & (d <= x.max() - 2 * step)
            & (abs(p.across - pos) <= max(1, np.ptp(y) / 2))
        )
    return visible


class TipStudy:
    archive = "shared_part_split_results.txt"
    baseline = "confirmed_split"

    def __init__(self, images, xs, n, inventory, sections, seed):
        self.methods = {}
        self.details = []
        self.step = sections.step
        if not self.step or not inventory.methods:
            return
        self.cut = inventory.body.base.cut
        self.k = inventory.body.base.k
        records = [self.read(im, x) for im, x in zip(images, xs, strict=True)]
        train = [r for r in records[:n] if r is not None]
        valid = [r for r in records[n:] if r is not None]
        if len(train) < 0.8 * n or len(valid) < 0.8 * (len(images) - n):
            return
        diffs = [
            comparison(im, r[0], t, self.step)
            for im, r in zip(images[:n], records[:n], strict=True)
            if r is not None
            for t in r[1]
        ]
        available = [d for d in diffs if d is not None]
        if not available:
            return
        self.terminal = window(available, self.step)
        avg = np.median([starts(t) for _, t in train])
        self.mean = avg
        self.predictors = {
            "median_tip": lambda p, t: np.full(2, avg),
            "opposite_tip": lambda p, t: starts(t)[::-1],
            "shuffled_tip": learn(train, seed, True),
            "neural_tip": learn(train, seed),
        }
        self.methods = (*self.predictors, "visible_tip", "traced_tip", "traced_only")
        self.limits = {}
        for name, predict in self.predictors.items():
            errors = np.stack(
                [abs(starts(t) - predict(p, t)) for p, t in train + valid]
            )
            self.limits[name] = errors.max()
            self.details.append(
                f"tip {name} {len(train)} {len(valid)} {errors[-len(valid) :].mean():.4f} {errors.max():.4f} {self.terminal.sum()}"
            )

    def read(self, im, x):
        p = measure(im, x, self.cut, self.k)
        ends = tips(im, p, self.step, self.cut)
        if ends is not None:
            return p, ends

    def locate(self, im, x, prior):
        outputs = dict.fromkeys(self.methods)
        if prior.any():
            return outputs
        record = self.read(im, x)
        if record is None:
            return outputs
        p, t = record
        for name, predict in self.predictors.items():
            exp = predict(p, t)
            err = abs(starts(t) - exp)
            idx = abs(starts(t) - self.mean).argmax()
            if err[idx] > self.limits[name]:
                outputs[name] = paint(p, t, idx, self.mean, self.step, self.terminal)
                if name == "opposite_tip":
                    outputs["traced_tip"] = paint(
                        p, t, idx, self.mean, self.step, self.terminal, True
                    )
                    outputs["traced_only"] = paint(
                        p,
                        t,
                        idx,
                        self.mean,
                        self.step,
                        np.zeros_like(self.terminal),
                        True,
                    )
                if name == "neural_tip":
                    outputs["visible_tip"] = paint(
                        p, t, idx, self.mean, self.step, np.zeros_like(self.terminal)
                    )
        return outputs
