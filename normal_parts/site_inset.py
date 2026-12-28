"""Separate changes inside a moving part from changes in its surrounding material."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .data import pose, translate
from .mode_tracks import detail, locate


def residuals(im, refs):
    h, w = im.shape[:2]
    dy, dx = h // 10, w // 10
    lim = min(4, dy, dx)
    masks = []
    for ref in refs:
        crop = ref[dy : h - dy, dx : w - dx]
        view = im[dy - lim : h - dy + lim, dx - lim : w - dx + lim].astype("f")
        _, _, _, (u, v) = cv.minMaxLoc(
            cv.matchTemplate(view, crop, cv.TM_CCOEFF_NORMED)
        )
        y = dy + v - lim
        x = dx + u - lim
        diff = im[y : y + len(crop), x : x + crop.shape[1]].astype("f") - crop
        diff -= np.median(diff, axis=(0, 1))
        mask = np.zeros((h, w), "f")
        mask[y : y + len(crop), x : x + crop.shape[1]] = np.abs(diff).max(2)
        masks.append(mask)
    return np.stack(masks)


def peak(ds):
    return min(cv.blur(d, (11, 11)).max() for d in ds)


def features(d):
    return np.dstack([cv.blur(d, (s, s)) for s in (1, 3, 7, 13)]) / 64


def fit(bank, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for d in bank:
        h, w = d.shape
        y, x = np.ogrid[:h, :w]
        radius = rng.uniform(0.04, 0.2) * min(h, w)
        target = (y - rng.integers(h)) ** 2 + (x - rng.integers(w)) ** 2 < radius**2
        modified = d + np.float32(rng.uniform(30, 150)) * target
        for label in (False, True):
            ids = rng.choice(np.flatnonzero(target == label), 64)
            rows.append(
                np.column_stack(
                    [features(modified).reshape(-1, 4)[ids], np.full(64, label)]
                )
            )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        z = torch.from_numpy(np.concatenate(rows).astype("f"))
        net = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(300):
            data = z[torch.randint(len(z), (512,))]
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(data[:, :4]).flatten(), data[:, 4]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def maps(net, d):
    p = net(torch.from_numpy(features(d))).sigmoid().numpy()[:, :, 0]
    return [cv.blur(d, (5, 5)) > 45, p > 0.5]


def put(shape, patch, x, y):
    mask = np.zeros(shape, bool)
    h, w = patch.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(shape[1], x + w), min(shape[0], y + h)
    if x0 < x1 and y0 < y1:
        mask[y0:y1, x0:x1] = patch[y0 - y : y1 - y, x0 - x : x1 - x]
    return mask


def aligned(im, obj):
    shift = pose(im, obj.template)
    z = translate(im, shift)
    return detail(z), shift, z


def extract(row, part, ref):
    view, _, z = row
    x, y, r = locate(view, ref, part.box)
    x, y = int(x), int(y)
    w, h = part.dims
    strength = (view[y : y + h, x : x + w] * ref).sum() / max(1.0, (ref**2).sum())
    return z[y : y + h, x : x + w], np.array([x, y, r, strength])


class Inset:
    names = (
        "inset_raw",
        "inset",
        "visible",
        "visible_raw",
        "peak_raw",
        "peak_neural",
        "inset_union",
    )

    @classmethod
    def learn(cls, region, train, val, seed):
        if region is None or region.tracks is None or not region.tracks.parts:
            return None
        self = cls()
        self.obj = obj = region.island
        self.parts = region.tracks.parts
        x, y, w, h = obj.box
        center = (x + w / 2, y + h / 2)
        self.part = part = min(
            self.parts,
            key=lambda p: np.linalg.norm(np.array(p.box[:2]) + p.dims / 2 - center),
        )
        labels = np.linalg.norm(obj.colors[:, None] - obj.centers, axis=-1).argmin(1)
        if len(np.unique(labels)) != len(obj.centers):
            return None
        rows = [aligned(im, obj) for im in train]
        held = [aligned(im, obj) for im in val]
        ref = part.ref
        for _ in range(3):
            patches = np.stack([extract(row, part, ref)[0] for row in rows])
            self.refs = np.stack(
                [
                    patches[labels == i].mean(0, dtype="f")
                    for i in range(len(obj.centers))
                ]
            )
            variation = self.refs.std(0).mean(2)
            ref = detail(self.refs.mean(0)) * np.exp(-variation / 10)
        self.ref = ref
        self.variable = variation > variation.max() * 0.3
        examples = [extract(row, part, ref) for row in rows + held]
        positions = np.stack([v for _, v in examples])
        self.low = positions.min(0)
        self.high = positions.max(0)
        bank = [
            residuals(im, self.refs[i : i + 1])[0]
            for (im, _), i in zip(examples[: len(train)], labels, strict=True)
        ]
        self.net = fit(bank, seed)
        self.peak = max(cv.blur(d, (11, 11)).max() for d in bank)
        counts = []
        for im, _ in examples[len(train) :]:
            ds = residuals(im, self.refs)
            self.peak = max(self.peak, peak(ds))
            d = ds[ds.mean((1, 2)).argmin()]
            counts.append([m.sum() for m in maps(self.net, d)])
        self.limit = np.max(counts, 0)
        return self

    def options(self, im, prior):
        row = aligned(im, self.obj)
        view, shift, z = row
        patch, position = extract(row, self.part, self.ref)
        if (position < self.low).any() or (position[:2] > self.high[:2]).any():
            return [prior] * len(self.names)
        x, y = np.int32(position[:2]) - shift
        ds = residuals(patch, self.refs)
        best = ds.mean((1, 2)).argmin()
        observed = np.linalg.norm(
            self.obj.centers - z[self.obj.core].mean(0), axis=1
        ).argmin()
        suspects = maps(self.net, ds[best])
        expected = maps(self.net, ds[observed])
        local = []
        for mask, change, limit in zip(suspects, expected, self.limit, strict=True):
            if mask.sum() > limit:
                local.append(put(prior.shape, change, x, y))
            else:
                local.append(prior)
        support = translate(self.obj.support.astype("B"), tuple(-v for v in shift)) > 0
        surface = prior
        if np.array_equal(prior, support):
            visible = self.obj.outer.copy()
            for part in self.parts:
                u, v, _ = locate(
                    view, self.ref if part is self.part else part.ref, part.box
                )
                w, h = part.dims
                visible[int(v) : int(v) + h, int(u) : int(u) + w] = False
            if best != observed:
                u, v = np.int32(position[:2])
                visible[
                    v : v + self.variable.shape[0], u : u + self.variable.shape[1]
                ] |= self.variable
            surface = translate(visible.astype("B"), tuple(-v for v in shift)) > 0
        refined = [surface, surface]
        if peak(ds) > self.peak:
            refined = [
                put(prior.shape, change, x, y) if change.any() else surface
                for change in expected
            ]
        raw, neural = local
        return [
            raw,
            neural,
            surface if neural is prior else neural,
            surface if raw is prior else raw,
            *refined,
            combine(prior, refined[-1], patch.shape[0] * patch.shape[1])
            if refined[-1] is not surface
            else surface,
        ]


def combine(prior, change, area):
    """Keep distinct evidence and avoid truncating damage that spans a large part."""
    if not (prior & change).any() or change.sum() > area / 3 and change.sum() < area:
        return prior | change
    return change
