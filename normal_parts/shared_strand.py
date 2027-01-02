"""Learn surface disruptions on straightened links between recurring supports."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import median_filter
from torch import nn

from . import shared_housing as previous
from .linked import supports
from .shared_attachment import Attachment, wire
from .shared_variants import groups


def strip(im, model):
    """Follow the median colored pixel across the gap, smoothing brief interruptions."""
    b = supports(im, *model.layout[:2])
    if len(b) != 2:
        return None
    w = wire(im, b, model.width)
    if w is None or not w[0].any():
        return None
    mask, _, (left, right) = w
    patch = im[:, left:right]
    color = np.median(patch[mask], 0)
    axis = color - color.mean()
    if np.linalg.norm(axis) < 15:
        return None
    fg = (patch @ axis) / (axis @ axis) > 0.45
    n = fg.sum(0)
    keep = n > 0
    if keep.mean() < 0.5:
        return None
    h = fg.cumsum(0)
    y = ((h > n // 2).argmax(0) + (h >= (n + 1) // 2).argmax(0)) * 0.5
    x = np.arange(len(y))
    y = np.interp(x, x[keep], y[keep])
    d = round(model.thick)
    if len(x) < max(64, 6 * d + 1):
        return None
    y = cv.GaussianBlur(median_filter(y, size=d + 1)[None], (0, 0), d * 0.5)[0]
    xy = np.stack(
        np.broadcast_arrays(left + x, y + np.arange(-d, d + 1)[:, None]), 2
    ).astype("f")
    return cv.remap(im, xy, None, cv.INTER_LINEAR), left, y


def restore(mask, left, y, shape):
    """Place strip pixels back at their original column and nearest image row."""
    out = np.zeros(shape, bool)
    rows, cols = np.where(mask)
    height = np.rint(y[cols]).astype(int) + rows - len(mask) // 2
    valid = (height >= 0) & (height < shape[0])
    out[height[valid], cols[valid] + left] = True
    return out


def residual(z):
    """Separate hue, color strength and intensity changes along each row."""
    v = z.astype("f")
    ref = np.median(v, 1, keepdims=True)
    u = ref[len(z) // 2, 0]
    axis = u - u.mean()
    axis /= max(np.linalg.norm(axis), 1)
    cross = np.cross(axis, np.ones(3, "f") / np.sqrt(3.0))
    d = v - ref
    return np.stack([d @ cross, d @ axis, d.mean(2)]).astype("f")


def raw(z):
    return np.stack([cv.blur(abs(x), (5, 1)) for x in residual(z)])


def limits(stack, d):
    """Allow each row its own peak healthy deviation plus one standard deviation."""
    pad = round(2.5 * d)
    a = np.stack([raw(z)[:, :, pad:-pad].max(2) for z in stack])
    return np.maximum(a.max(0) + a.std(0), 1)[:, :, None]


def edit(z, d, rng):
    h, w = z.shape[:2]
    x = int(rng.integers(3 * d, w - 3 * d))
    y = int(rng.integers(d // 2, 1 + d + d // 2))
    mask = np.zeros((h, w), "B")
    cv.ellipse(
        mask,
        (x, y),
        (int(rng.integers(2, 3 * d)), int(rng.integers(1, d // 2 + 1))),
        float(rng.uniform(-25, 25)),
        0,
        360,
        1,
        -1,
    )
    center = np.median(z[d], 0)
    if rng.random() < 0.5:
        c = rng.uniform(0, 255, 3)
    else:
        c = center.mean() + rng.normal(0, 8, 3)
    alpha = cv.GaussianBlur(
        mask.astype("f"), (0, 0), rng.uniform(0.4, 1.3)
    ) * rng.uniform(0.2, 1)
    return (z + (c - z) * alpha[:, :, None]).clip(0, 255).astype("B"), mask, x


def inputs(z, limit):
    r = residual(z) / limit
    return np.concatenate(
        [
            r,
            np.abs(r),
            np.broadcast_to(
                np.linspace(-1, 1, len(z), dtype="f")[:, None], z.shape[:2]
            )[None],
        ]
    )


@torch.random.fork_rng(devices=[])
def train(rows, d, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x = []
    y = []
    for z, lim in rows:
        for _ in range(6):
            a, t, j = edit(z, d, rng)
            start = max(0, min(z.shape[1] - 64, j - int(rng.integers(16, 49))))
            x.append(inputs(a, lim)[:, :, start : start + 64])
            y.append(t[:, start : start + 64])
    x = torch.from_numpy(np.stack(x))
    y = torch.from_numpy(np.stack(y)).float()
    model = nn.Sequential(
        nn.Conv2d(7, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(12, 1, 3, padding=1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(400):
        i = torch.randint(len(y), (12,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            model(x[i])[:, 0], y[i], pos_weight=torch.tensor(3.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def response(model, z, lim):
    return model(torch.from_numpy(inputs(z, lim)[None]))[0, 0].numpy()


def center(shape, d):
    """Keep alarm peaks away from the support edges and background."""
    core = np.zeros(shape, bool)
    r = round(d / 5)
    pad = round(2.5 * d)
    core[d - r : d + r + 1, pad:-pad] = True
    return core


def select(z, centers):
    color = np.median(z[len(z) // 2], 0)
    return int(np.linalg.norm(centers - color, axis=1).argmin())


def grow(values, seeds, level):
    _, labels = cv.connectedComponents((values > level).astype("B"))
    ids = np.unique(labels[seeds])
    return np.isin(labels, ids[ids > 0])


def calibrate(net, rows, d, seed):
    rng = np.random.default_rng(seed + 1)
    levels = np.arange(-2, 4)
    scores = []
    for z, lim in rows:
        for _ in range(3):
            altered, target, _ = edit(z, d, rng)
            q = response(net, altered, lim)
            scores.append(
                [
                    200
                    * ((q > level) & target).sum()
                    / ((q > level).sum() + target.sum())
                    for level in levels
                ]
            )
    return int(levels[np.mean(scores, 0).argmax()])


@dataclass
class Strand:
    attachment: Attachment
    centers: np.ndarray
    references: list
    pooled: np.ndarray
    net: nn.Module
    peak: float
    level: int

    @classmethod
    def learn(cls, images, valid, seed):
        model = Attachment.learn(images, valid, seed)
        if model is None:
            return None
        d = round(model.thick)
        if d < 4:
            return None
        samples = [strip(np.rot90(im, model.turn), model) for im in [*images, *valid]]
        if any(s is None for s in samples):
            return None
        patches = [s[0] for s in samples]
        n = len(images)
        colors = np.stack([np.median(z[d], 0) for z in patches[:n]])
        labels = groups(colors[:, None, None, :])
        if labels is None:
            labels = np.zeros(n, int)
        centers = np.stack([colors[labels == i].mean(0) for i in np.unique(labels)])
        ids = np.array([select(z, centers) for z in patches])
        if len(np.unique(ids[:n])) != len(centers):
            return None
        refs = [
            limits([z for j, z in enumerate(patches) if ids[j] == i], d)
            for i in range(len(centers))
        ]
        rows = [(z, refs[i]) for z, i in zip(patches, ids, strict=True)]
        net = train(rows[:n], d, seed)
        peak = max(
            response(net, z, lim)[center(z.shape[:2], d)].max() for z, lim in rows
        )
        level = calibrate(net, rows[n:], d, seed)
        return cls(model, centers, refs, limits(patches, d), net, float(peak), level)

    def options(self, image, prior):
        out = dict.fromkeys(
            ("prior", "pooled", "grouped", "zero", "calibrated", "joint"), prior
        )
        if prior.any():
            return out
        im = np.rot90(image, self.attachment.turn)
        sample = strip(im, self.attachment)
        if sample is None:
            return out
        z, left, y = sample
        d = round(self.attachment.thick)
        core = center(z.shape[:2], d)
        lim = self.references[select(z, self.centers)]
        signal = raw(z)
        q = response(self.net, z, lim)
        for key, values, peak, level in [
            ("pooled", (signal / self.pooled).max(0), 1, 0.5),
            ("grouped", (signal / lim).max(0), 1, 0.5),
            ("zero", q, self.peak, 0),
            ("calibrated", q, self.peak, self.level),
        ]:
            mask = grow(values, core & (values > peak), level)
            out[key] = np.rot90(
                restore(mask, left, y, im.shape[:2]), -self.attachment.turn
            )
        # A break can erase the color signal entirely. Use the common reference
        # only when the network found no local surface damage.
        out["joint"] = out["zero"] if out["zero"].any() else out["pooled"]
        return out


@dataclass
class Inspector:
    base: previous.Inspector
    strand: Strand | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            previous.Inspector.learn(sources, images, valid, seed),
            Strand.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.strand is None else self.strand.options(image, prior)["joint"]
        )
