"""Recognize mixed appearances in exposed material around independently moving parts."""

import cv2 as cv
import numpy as np
import torch

from .data import translate
from .mode_tracks import locate
from .site_imprint import frame
from .site_inset import aligned, put
from .tint import support


def evidence(pixels, refs, scales):
    distance = np.abs((pixels - refs) / (scales + 5)).mean(-1)
    missing = pixels.max(-1) < refs.max(-1).min(0) * 0.5
    return np.float32(
        [
            distance.clip(0, 4).mean(1).min(),
            (distance > 2).mean(1).min(),
            missing.mean() * 10,
        ]
    )


def fit(x, y, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(
            torch.nn.Linear(3, 12), torch.nn.SiLU(), torch.nn.Linear(12, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.03)
        samples = torch.tensor(np.stack(x))
        target = torch.tensor(y, dtype=torch.float32)
        for _ in range(200):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                net(samples).flatten(), target
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


def outline(prior, visible, material, horizontal):
    axis = 1 - int(horizontal)
    indices = np.flatnonzero(prior.any(axis))
    bounds = np.flatnonzero(material.any(axis))
    if not len(indices) or not len(bounds):
        return prior
    a, b = bounds[[0, -1]]
    left, right = indices[[0, -1]]
    margin = (b - a) * 0.1
    if left > a + margin and right < b - margin:
        return prior
    grid = np.ogrid[: material.shape[0], : material.shape[1]][1 - axis]
    if left > a + margin:
        visible = visible & (grid >= left)
    if right < b - margin:
        visible = visible & (grid <= right)
    return visible & material


class Blend:
    names = ("blend_distance", "blend_neural")

    @classmethod
    def learn(cls, imprint, field, train, val, seed):
        if imprint is None or field is None or len(field.ref) < 2:
            return None
        self = cls()
        self.imprint = imprint
        self.horizontal = field.horizontal
        inner = imprint.inner
        self.frames = []
        for p in inner.parts:
            box = imprint.outline if p is inner.part else frame(inner, train[::4], p)
            if box is None:
                return None
            self.frames.append((p, box))
        refs, scales = [
            a.swapaxes(1, 2) if field.horizontal else a
            for a in (field.ref, field.scale)
        ]
        self.core, self.material, _ = support(refs, inner.obj.template)
        if not self.core.any():
            return None
        self.refs, self.scales = refs[:, self.core], scales[:, self.core]
        rng = np.random.default_rng(seed)
        x, y = [], []
        labels = np.linalg.norm(
            inner.obj.colors[:, None] - inner.obj.centers, axis=-1
        ).argmin(1)
        for im, i in zip(train[::3], labels[::3], strict=True):
            z = aligned(im, inner.obj)[2][self.core]
            subset = rng.integers(len(z), size=1024)
            r, s = self.refs[:, subset], self.scales[:, subset]
            p = z[subset].astype("f")
            other = (i + rng.integers(1, len(r))) % len(r)
            portion = rng.random(len(p)) < rng.uniform(0.2, 0.8)
            mixed = p.copy()
            mixed[portion] += rng.uniform(0.4, 1) * (r[other, portion] - p[portion])
            absent = p.copy()
            absent[portion] *= rng.uniform(0, 0.3)
            local = p.copy()
            small = rng.random(len(p)) < rng.uniform(0, 0.1)
            local[small] = r[other, small]
            x.extend(evidence(obs, r, s) for obs in (p, mixed, absent, local))
            y.extend([0, 1, 0, 0])
        self.net = fit(x, y, seed)
        healthy = [self.measure(aligned(im, inner.obj))[0] for im in val]
        self.limit = np.max(healthy, axis=0)
        return self

    def measure(self, row):
        view, _, z = row
        visible = np.ones(view.shape, "B")
        reliable = True
        for p, (mask, pad) in self.frames:
            bank = self.imprint.bank[0] if p is self.imprint.inner.part else [p.ref]
            x, y, score = max(
                (locate(view, r, p.box) for r in bank), key=lambda a: a[2]
            )
            reliable &= score >= p.floor
            visible[put(view.shape, mask, int(x) - pad, int(y) - pad)] = 0
        visible = cv.erode(visible, np.ones((3, 3), "B")) > 0
        keep = visible[self.core]
        if not keep.any():
            return np.zeros(2), visible, False
        f = evidence(z[self.core][keep], self.refs[:, keep], self.scales[:, keep])
        with torch.no_grad():
            return (
                np.array([f[0], self.net(torch.from_numpy(f)).item()]),
                visible,
                reliable and f[2] < 0.2,
            )

    def options(self, im, prior):
        if prior.sum() < 0.1 * self.core.sum():
            return [prior] * 2
        row = aligned(im, self.imprint.inner.obj)
        scores, visible, ok = self.measure(row)
        if not ok:
            return [prior] * 2
        shift = row[1]
        local = translate(prior.astype("B"), shift) > 0
        m = outline(local, visible, self.material, self.horizontal)
        if m is local or not (m & local).any():
            return [prior] * 2
        result = translate(m.astype("B"), tuple(-v for v in shift)) > 0
        return [
            result if scores[0] > 2 * self.limit[0] else prior,
            result if scores[1] > max(0, self.limit[1]) else prior,
        ]
