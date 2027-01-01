"""Identify material outside the regions explained by the learned inventory."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .shared_residual_count import Inventory, spectrum


def remaining(p, d, area, span, margin=8):
    m = cv.resize(area, (640, 440), interpolation=cv.INTER_NEAREST)
    for y, x in p:
        cv.circle(
            m, (round((x + 0.5) * 5), round((y + 0.5) * 440 / 96)), 30 + margin, 0, -1
        )
    for s, j, c, a, _ in d:
        box = cv.boxPoints(
            (
                tuple((c + 0.5) * 4),
                (float(span * 4 + margin * 2), float(36 + margin * 2)),
                float(a),
            )
        )
        cv.fillConvexPoly(m, np.rint(box).astype("i"), 0)
    return m


def features(im):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    a = cv.resize(g, (320, 220), interpolation=cv.INTER_AREA)
    z = [a / 128]
    for k in (3, 7, 17, 33):
        u = cv.blur(a, (k, k))
        w = cv.blur(a * a, (k, k)) - u * u
        z.extend([(a - u) / 40, np.sqrt(w.clip(min=0)) / 40])
    bgr = cv.resize(im.astype("f"), (320, 220), interpolation=cv.INTER_AREA)
    z.extend([(bgr[:, :, j] - a) / 15 for j in (0, 2)])
    r = cv.resize(
        np.abs(g - cv.blur(g, (7, 7))), (320, 220), interpolation=cv.INTER_AREA
    )
    z.extend([cv.blur(r, (j, j)) / 10 for j in (3, 9)])
    return np.stack(z, -1)


def training_pixels(b, pts, ds, inventory):
    g = cv.cvtColor(b, cv.COLOR_BGR2GRAY)
    m = remaining(
        pts, ds[: inventory.count], inventory.rest.area, max(inventory.lengths)
    )
    p = np.zeros_like(g)
    for y, x in pts:
        cv.circle(p, (round((x + 0.5) * 5), round((y + 0.5) * 440 / 96)), 24, 1, -1)
    for s, j, c, a, _ in ds[: inventory.count]:
        box = cv.boxPoints(
            (tuple((c + 0.5) * 4), (float(inventory.lengths[j] * 4), 20.0), float(a))
        )
        cv.fillConvexPoly(p, np.rint(box).astype("i"), 1)
    x = features(b)
    fg = (p[::2, ::2] > 0) & (x[:, :, 0] > 0.75)
    bg = m[::2, ::2] > 0
    return [torch.tensor(x[v]) for v in (fg, bg, bg & (x[:, :, 0] > 0.9))]


@torch.random.fork_rng(devices=[])
def fit(ims, cs, ds, inventory, seed, steps=500):
    torch.manual_seed(seed)
    rows = [
        training_pixels(im, pt, d, inventory)
        for im, pt, d in zip(ims, cs, ds, strict=True)
    ]
    pools = [torch.cat(items) for items in zip(*rows, strict=True)]
    if not len(pools[0]) or not len(pools[1]):
        return None
    if not len(pools[2]):
        pools[2] = pools[1]
    net = nn.Sequential(
        nn.Linear(13, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for j in range(steps):
        x = torch.cat(
            [
                p[torch.randint(len(p), (k,))]
                for p, k in zip(pools, [512, 256, 256], strict=True)
            ]
        )
        pred = net(x).flatten()
        loss = F.softplus(-pred[:512]).mean() + F.softplus(pred[512:]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def grow(g, p, allowed):
    """Expand only into connected surfaces with supported boundaries."""
    out = p.copy()
    y, x = np.where(p)
    if not len(y):
        return out
    pad = 90
    sy = slice(max(0, y.min() - pad), min(g.shape[0], y.max() + pad))
    sx = slice(max(0, x.min() - pad), min(g.shape[1], x.max() + pad))
    a = g[sy, sx]
    q = p[sy, sx]
    m = allowed[sy, sx]
    ring = cv.dilate(q.astype("B"), np.ones((13, 13), "B")) > 0
    for t in (85, 105, 125):
        z = cv.morphologyEx(
            (a > t).astype("B") * m, cv.MORPH_CLOSE, np.ones((7, 7), "B")
        )
        n, labels, st, _ = cv.connectedComponentsWithStats(z)
        counts = np.bincount(labels[q], minlength=n)
        for j in np.flatnonzero(counts >= 0.4 * q.sum()):
            if j == 0 or st[j, 4] > q.sum() * 5:
                continue
            region = labels == j
            bound = region & (cv.erode(region.astype("B"), np.ones((7, 7), "B")) == 0)
            if (ring & bound).sum() >= 0.7 * bound.sum():
                out[sy, sx] |= region
                return out
    return out


def strongest(signal, allowed, interior):
    hot = cv.morphologyEx(
        signal.astype("B") * allowed, cv.MORPH_CLOSE, np.ones((9, 9), "B")
    )
    n, labels = cv.connectedComponents(hot)
    sizes = np.bincount(labels.ravel(), weights=(interior * hot).ravel(), minlength=n)
    best = int(sizes.argmax())
    return sizes[best], (labels == best) & (best != 0)


class Material(Inventory):
    def __init__(self, rest, images, centers, n, seed):
        images = list(images)
        super().__init__(rest, images, centers, n, seed)
        self.material = None
        if not self.active:
            return
        images = [cv.resize(im, (640, 440)) for im in images]
        self.material = fit(
            images[:n], centers[:n], self.reference_candidates[:n], self, seed
        )
        if self.material is None:
            return
        self.span = max(self.lengths) + np.ptp(self.lengths)
        core = cv.erode(
            rest.area,
            np.ones((15, 15), "B"),
            borderType=cv.BORDER_CONSTANT,
            borderValue=0,
        )
        self.interior = cv.resize(core, (640, 440), interpolation=cv.INTER_NEAREST)
        self.limits = {}
        for im, c, ds in zip(images, centers, self.reference_candidates, strict=True):
            for key, (size, _) in self.evidence(im, c, ds).items():
                self.limits[key] = max(self.limits.get(key, 0), size)

    @torch.no_grad()
    def explain(self, g, ds):
        if len(ds) <= self.count:
            return ds
        row = [spectrum(g, d, self.lengths) for d in ds]
        positive = self.selected(row)["neural"]
        if len(positive) < self.count:
            return ds[: self.count]
        return [ds[i] for i in positive]

    @torch.no_grad()
    def evidence(self, im, c, ds):
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        g = gray.astype("f")
        used = self.explain(gray, ds)
        allowed = remaining(c, used, self.rest.area, self.span)
        pred = (
            self.material(torch.from_numpy(features(im))).squeeze(-1).sigmoid().numpy()
        )
        material = cv.resize(pred, (640, 440)) > 0.5
        texture = cv.blur(np.abs(g - cv.blur(g, (7, 7))), (7, 7)) > 9
        return {
            key: strongest(signal, allowed, self.interior)
            for key, signal in [
                ("texture", texture),
                ("material", material),
                ("both", material | texture),
            ]
        }

    def analyze(self, image, points, prior, sample, ds):
        result = super().analyze(image, points, prior, sample, ds)
        if self.material is None or result["complete"].any():
            return result
        im = cv.resize(image, (640, 440))
        for key, (size, mask) in self.evidence(im, points, ds).items():
            if size <= self.limits[key]:
                continue

            def resize(v):
                return (
                    cv.resize(
                        v.astype("B"),
                        image.shape[1::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                )

            result[key] = resize(mask)
            if key in ("both", "material"):
                g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
                allowed = remaining(
                    points, self.explain(g, ds), self.rest.area, max(self.lengths), 3
                )
                result[key + "_grown"] = resize(grow(g, mask, allowed))
        return result


def combine(candidates, reviewed):
    before = reviewed["complete"]
    result = {"prior": reviewed["prior"], "baseline": before}
    for key in ("texture", "material", "material_grown", "both", "both_grown"):
        result[key] = before if before.any() else candidates.get(key, before)
    return result
