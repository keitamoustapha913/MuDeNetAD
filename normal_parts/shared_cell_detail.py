"""Model partial objects in registered coordinates and learn outlines of unusual material."""

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch import nn

from . import grid_fragment as fragment
from . import grid_material as material
from .grid_instances import sections
from .live_grid import shrink


def features(im, distances):
    d = distances[material.bins(im)]
    y = im.astype("f")
    delta = abs(y - np.median(y.reshape(-1, 3), 0)).max(2)
    raw = np.stack([d, np.ptp(y, 2), delta], -1)
    return np.concatenate([raw, cv.blur(raw, (5, 5)), cv.blur(raw, (13, 13))], -1) / 64


@torch.random.fork_rng(devices=[])
def fit(examples, distances, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = []
    for im in examples:
        mask = np.ptp(im, 2) > 65
        if mask.sum() < 80:
            continue
        donor = im.copy()
        if rng.random() < 0.5:
            y, x = np.argwhere(mask)[rng.integers(mask.sum())]
            v, u = np.indices(mask.shape)
            mask &= (v - y) ** 2 + (u - x) ** 2 < rng.uniform(6, 23) ** 2
        else:
            mask = np.roll(mask, tuple(rng.integers(-30, 30, 2)), (0, 1))
        color = rng.uniform(0, 255, 3)
        donor[mask] = np.clip(0.25 * donor[mask] + 0.75 * color, 0, 255)
        x = features(donor, distances)
        for group in (mask, ~mask):
            ids = np.flatnonzero(group)
            if len(ids):
                idx = rng.choice(ids, 128)
                data.append(np.column_stack([x.reshape(-1, 9)[idx], mask.ravel()[idx]]))
    bank = torch.from_numpy(np.concatenate(data)).float()
    net = nn.Sequential(
        nn.Linear(9, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    for _ in range(500):
        x = bank[torch.randint(len(bank), (512,))]
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[:, :9])[:, 0], x[:, 9]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def crops(im, axes):
    for l, t, r, b in sections(shrink(im), axes)[0]:
        yield np.s_[2 * t + 6 : 2 * b - 6, 2 * l + 6 : 2 * r - 6]


class Detail:
    @torch.random.fork_rng(devices=[])
    def __init__(self, axes, train, valid, seed):
        self.axes = axes
        self.fragments = fragment.fit(
            *[np.stack([shrink(im) for im in images]) for images in (train, valid)],
            seed,
        )
        counts = np.zeros(64**3, np.int64)
        examples = []
        for i, im in enumerate(train):
            for j, region in enumerate(crops(im, axes)):
                crop = im[region]
                counts += np.bincount(
                    material.bins(crop).ravel(), minlength=len(counts)
                )
                if (i + j) % 12 == 0:
                    examples.append(crop.copy())
        self.distances = (
            distance_transform_edt(counts.reshape(64, 64, 64) < 3).astype("f").ravel()
            * 4
        )
        self.net = fit(examples, self.distances, seed)
        self.limit = max(self.peak(im)[0] for im in valid)

    def peak(self, im):
        field = cv.blur(self.distances[material.bins(im)], (5, 5))
        return max(
            ((float(field[r].max()), r) for r in crops(im, self.axes)),
            key=lambda a: a[0],
        )

    @torch.no_grad()
    def options(self, im):
        out = {}
        if self.fragments:
            xy, model, net, limit, _ = self.fragments
            small = shrink(im)
            match = fragment.search(small[None], xy, model).get(0)
            if match is not None and match[0] > limit:
                _, _, _, masks = fragment.predict(small, model, match, net)
                for k, v in zip(("seen", "decode", "template"), masks, strict=True):
                    out[k] = v > 0
        peak, r = self.peak(im)
        if peak > self.limit:
            x = features(im[r], self.distances)
            prob = self.net(torch.from_numpy(x))[:, :, 0].sigmoid().numpy()
            for k, v in [
                ("rare", x[:, :, 0] * 64 > self.limit * 0.5),
                ("wide", prob > 0.1),
                ("net", prob > 0.5),
                ("strict", prob > 0.9),
            ]:
                if v.any():
                    out[k] = np.zeros(im.shape[:2], bool)
                    out[k][r] = v
        return out


def choose(areas, prior):
    if areas.get("decode", 0):
        return "decode"
    rare = areas.get("rare", 0)
    if rare < max(25, prior * 0.01):
        return None
    if rare >= 100 and areas.get("strict", 0) > rare * 1.25:
        return "strict"
    return "rare"


class CellReview:
    """Use aligned reconstruction on repeated arrays and preserve other routes."""

    def __init__(self, prior, detail=None):
        self.prior = prior
        self.detail = detail

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_cells import discover
        from .shared_dividers import ArrayInspector
        from .shared_face import FaceReview

        axes = discover(train)
        if axes is None:
            return cls(FaceReview.learn(train, valid, seed))
        if max(train.shape[1:3]) != 640:
            raise ValueError("Expected 640-pixel long edge")
        return cls(
            ArrayInspector.learn(train, valid, seed), Detail(axes, train, valid, seed)
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.detail is None:
            return prior
        opts = self.detail.options(image)
        key = choose({k: m.sum() for k, m in opts.items()}, prior.sum())
        return opts.get(key, prior)
