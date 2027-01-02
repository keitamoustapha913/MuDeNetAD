"""Learn contiguous component occupancy from confidently aligned healthy parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_material_edge as previous
from . import shared_pairing as paired
from . import shared_residue as dense
from .shared_shortfall import Shortfall


@dataclass
class Strip:
    origin: np.ndarray
    axis: np.ndarray
    quality: float
    pixels: np.ndarray


def sample(gray, origin, axes, start, stop, radius, step):
    normal = np.c_[-axes[:, 1], axes[:, 0]]
    along = np.arange(start, stop, step, dtype="f")
    across = np.arange(-radius, radius + 1, step, dtype="f")
    coords = (
        along[None, None, :, None] * axes[:, None, None, :]
        + across[None, :, None, None] * normal[:, None, None, :]
    )
    return cv.remap(
        gray, coords.reshape(-1, len(along), 2) + origin, None, cv.INTER_LINEAR
    ).reshape(len(axes), len(across), -1)


def extract(im, prob, model, *, threshold=0.24):
    field = cv.blur(prob[1], (7, 7))
    return match_centers(im, field, model, threshold, 9)


def match_centers(im, field, model, threshold, window):
    """Align the same healthy template at local maxima of a quarter-scale field."""
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    ys, xs = np.where(
        (field == cv.dilate(field, np.ones((window, window), "B")))
        & (field > threshold)
    )
    angle = np.arange(180) * np.pi / 90
    axes = np.c_[np.cos(angle), np.sin(angle)].astype("f") * model.scale
    # Resample the learned shorter template in width-normalized coordinates.
    template = model.residue.model.refs[0]
    w = model.residue.model.width
    tpl = sample(template, np.array([w, w], dtype="f"), axes[:1], 0, 75, 15, 1)[0]
    res = []
    for y, x in zip(ys, xs, strict=True):
        q = np.array([x, y], dtype="f") * 4 + 1.5
        coarse = sample(gray, q, axes[::4], -24, 68, 24, 1)
        values = [
            cv.minMaxLoc(cv.matchTemplate(c, tpl, cv.TM_CCOEFF_NORMED))[1]
            for c in coarse
        ]
        k = np.argmax(values) * 4
        neighborhood = axes[np.arange(k - 5, k + 6) % len(axes)]
        crops = sample(gray, q, neighborhood, -22, 176, 22, 1)
        scores = [
            cv.minMaxLoc(cv.matchTemplate(c[:, :86], tpl, cv.TM_CCOEFF_NORMED))
            for c in crops
        ]
        j = np.argmax([s[1] for s in scores])
        _, quality, _, (x0, y0) = scores[j]
        axis = neighborhood[j]
        pt = q + (x0 - 6) * axis + (y0 - 7) * np.array([-axis[1], axis[0]])
        if any(np.linalg.norm(pt - r.origin) < 20 * model.scale for r in res):
            continue
        res.append(
            Strip(pt, axis, quality, crops[j, y0 : y0 + 31, x0 : x0 + 184].copy())
        )
    return res


def features(rows):
    z = np.stack([r.pixels for r in rows]).astype("f")
    x = torch.tensor(z[:, 5:26].reshape(len(z), 7, 3, -1).mean(2)) / 100 - 1
    d = z[:, 9:22].mean(1)
    windows = np.lib.stride_tricks.sliding_window_view(d, 11, axis=1).mean(2)
    return x, windows[:, 55:163] - windows[:, 66:174]


@torch.random.fork_rng(devices=[])
def train(rows, ends, seed):
    if not rows:
        return None
    torch.manual_seed(seed)
    x, diff = features(rows)
    y = diff.argmax(1) + 50
    ids = np.array(
        [
            i
            for i, r in enumerate(rows)
            if r.quality > 0.7
            and min(abs(y[i] - t) for t in ends) <= 8
            and diff[i].max() > 50
        ]
    )
    if len(ids) < 8:
        return None
    t = torch.tensor(np.arange(184)[None, :] < y[:, None] + 16).float()
    net = nn.Sequential(
        nn.Conv1d(7, 16, 7, padding=3),
        nn.SiLU(),
        nn.Conv1d(16, 16, 7, padding=6, dilation=2),
        nn.SiLU(),
        nn.Conv1d(16, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.009)
    for _ in range(180):
        ix = ids[torch.randint(len(ids), (24,)).numpy()]
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[ix])[:, 0, 40:-8], t[ix, 40:-8]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@dataclass
class Part:
    strip: Strip
    end: int
    drop: float

    def paint(self, mask, start, stop, half):
        axis = self.strip.axis
        frame = np.stack([axis, [-axis[1], axis[0]]])
        corners = np.array([[start, -half], [stop, -half], [stop, half], [start, half]])
        quad = self.strip.origin + corners @ frame
        cv.fillConvexPoly(mask.view("B"), np.rint(quad).astype("i"), 1)


def endpoint(prob):
    # Maximize agreement with one occupied prefix and one empty suffix.
    return int(np.cumsum(prob[35:162] - 0.5).argmax() + 36)


@torch.no_grad()
def measure(rows, net):
    if not rows:
        return []
    x, diff = features(rows)
    pred = net(x)[:, 0, 16:].sigmoid().numpy() if net is not None else None
    parts = []
    for i, r in enumerate(rows):
        if r.quality < 0.7:
            continue
        if pred is None:
            pos = int(diff[i].argmax() + 50)
        else:
            if pred[i, 30:57].mean() < 0.9:
                continue
            pos = endpoint(pred[i])
        if 50 <= pos < 158:
            parts.append(Part(r, pos, float(diff[i, pos - 50])))
    return parts


def probabilities(image, model):
    x = dense.channels(image)
    flips = [(), (1,), (2,), (1, 2)]
    maps = dense.predict_maps(model.residue.net, [np.flip(x, axes) for axes in flips])
    return np.mean([np.flip(a, axes) for a, axes in zip(maps, flips, strict=True)], 0)


def strips(image, model, *, threshold=0.24):
    return extract(image, probabilities(image, model), model, threshold=threshold)


def early(parts, ends):
    return [p for p in parts if 55 <= p.end < ends[0] - 15]


def excess(parts, ends):
    # A complete set plus one item. Both copies are plausible replacements.
    groups = [[p for p in parts if abs(p.end - t) <= 8 and p.drop > 35] for t in ends]
    if sorted(map(len, groups)) != [1, 2]:
        return []
    return max(groups, key=len)


def limits(groups, ends):
    floor = max([35.0] + [p.drop for g in groups for p in early(g, ends)])
    quality = max(
        [0.0]
        + [
            min(p.strip.quality for p in extras)
            for g in groups
            if (extras := excess(g, ends))
        ]
    )
    drops = [
        p.drop
        for g in groups
        for p in g
        if p.drop > 50 and min(abs(p.end - t) for t in ends) <= 8
    ]
    if drops:
        floor = max(floor, float(np.percentile(drops, 10)))
    return floor, quality


def draw(parts, ends, calibration, shape):
    floor, quality = calibration
    short = np.zeros(shape, bool)
    extra = np.zeros(shape, bool)
    for p in early(parts, ends):
        if p.drop > floor:
            stop = ends[0] if any(q.end > np.mean(ends) for q in parts) else ends[1]
            p.paint(short, p.end, stop, 12)
    copies = excess(parts, ends)
    if copies and min(p.strip.quality for p in copies) > quality:
        for p in copies:
            p.paint(extra, -16, 16, 16)
            p.paint(extra, 16, p.end, 11)
    return short, extra


def supported(copies, confirmed, ends):
    # Both alleged duplicates must independently look like complete parts.
    return len(copies) == 2 and all(
        any(q.strip is p.strip and p.end >= ends[0] - 8 for p in confirmed)
        for q in copies
    )


@dataclass
class Occupancy:
    model: Shortfall
    net: nn.Module
    calibration: dict

    @classmethod
    def learn(cls, model, images, valid, seed):
        if model is None or not len(images) or not len(valid):
            return None
        groups = [strips(im, model) for im in [*images, *valid]]
        return cls.fit(model, groups, len(images), seed)

    @classmethod
    def fit(cls, model, groups, n, seed):
        net = train([r for g in groups[:n] for r in g], model.ends, seed)
        if net is None:
            return None
        calibration = {
            key: limits([measure(g, method) for g in groups], model.ends)
            for key, method in [("direct", None), ("joint", net)]
        }
        return cls(model, net, calibration)

    def decide(self, rows, prior):
        out = dict.fromkeys(
            ("prior", "direct", "short", "extra", "neural", "joint"), prior
        )
        if prior.any():
            return out
        ends = self.model.ends
        direct = measure(rows, None)
        confirmed = measure(rows, self.net)
        d_short, d_extra = draw(direct, ends, self.calibration["direct"], prior.shape)
        short, extra = draw(confirmed, ends, self.calibration["joint"], prior.shape)
        out["direct"] = d_short | d_extra
        out["neural"] = short | extra
        out["short"] = short
        copies = excess(direct, ends)
        if d_extra.any() and supported(copies, confirmed, ends):
            extra = d_extra
        out["extra"] = extra
        out["joint"] = short | extra
        return out

    def options(self, image, prior):
        return self.decide([] if prior.any() else strips(image, self.model), prior)


def find_model(base):
    while base is not None and not isinstance(base, paired.Inspector):
        base = getattr(base, "base", getattr(base, "previous", None))
    return base.base.shortfall if base is not None else None


@dataclass
class Inspector:
    base: previous.Inspector
    occupancy: Occupancy | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(base, Occupancy.learn(find_model(base), images, valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.occupancy is None
            else self.occupancy.options(image, prior)["joint"]
        )
