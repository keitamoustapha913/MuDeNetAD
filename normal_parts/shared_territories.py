"""Discover repeated territories from transferred patch codes and learn occupancy."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import nnls

from . import shared_atlas as at
from . import shared_pigment as pigment
from . import shared_tally as tally


def softmaps(net, x, side=96):
    return torch.cat(
        [
            at.profiles(
                net,
                torch.tensor(np.stack([at.patches(im, side) for im in x[k : k + 8]])),
            )
            .reshape(-1, side, side, 24)
            .permute(0, 3, 1, 2)
            for k in range(0, len(x), 8)
        ]
    ).numpy()


def regions(z):
    for j, im in enumerate(z.mean(0)):
        if im.max() < 0.05:
            continue
        for frac in (0.2, 0.35, 0.5, 0.65):
            a = cv.GaussianBlur(im, (3, 3), 0.65)
            _, m, stats, centers = cv.connectedComponentsWithStats(
                (a > frac * a.max()).astype("B")
            )
            ids = np.flatnonzero(
                (stats[:, 4] >= im.size * 0.003)
                & (stats[:, 4] <= im.size * 0.32)
                & (stats[:, 4] > 0.45 * stats[:, 2] * stats[:, 3])
            )
            ids = ids[ids != 0]
            if len(ids) < 3:
                continue
            sel = stats[ids, 4]
            keep = ids[abs(sel / np.median(sel) - 1) < 0.45]
            if not 3 <= len(keep) <= 255:
                continue
            if stats[keep, 4].sum() < 0.1 * im.size:
                continue
            yield j, frac, m, keep, centers[keep]


def island(reg):
    _, _, m, ii, c = reg
    area = np.isin(m, ii)
    _, labels = cv.distanceTransformWithLabels(
        (~area).astype("B"), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL
    )
    ids = m[area]
    return np.stack([ids[labels - 1] == i for i in ii]), area, c


def buildviews(a, side=192):
    return np.stack(
        [cv.resize(im, (side, side), interpolation=cv.INTER_AREA) for im in a]
    )


def cells(reg, side=192):
    t, area, c = island(reg)
    lab = t.argmax(0)
    raw = cv.resize(lab.astype("B"), (side, side), interpolation=cv.INTER_NEAREST)
    core = cv.resize(area.astype("B"), (side, side), interpolation=cv.INTER_NEAREST)
    return raw, core, c


def quantize(im):
    b = (im >> 5).astype("i")
    return b[..., 0] * 64 + b[..., 1] * 8 + b[..., 2]


def invfit(ims, labels, n):
    q = quantize(ims)
    base = quantize(np.median(ims, axis=0).astype("B"))
    x = (
        np.stack(
            [
                np.bincount((b + labels * 512).ravel(), minlength=n * 512).reshape(
                    n, 512
                )
                for b in q
            ]
        )
        .reshape(-1, 512)
        .astype(float)
    )
    keep = x.sum(0) > 0
    keep[np.unique(base)] = False
    if not keep.any():
        return None
    mat = x[:, keep]
    y = np.ones(len(mat))
    table = np.zeros(512)
    table[keep] = nnls(
        np.vstack([mat, np.eye(mat.shape[1]) * 10]), np.r_[y, np.zeros(mat.shape[1])]
    )[0]
    return table


def totals(mass, lab, n):
    return np.bincount(lab.ravel(), mass.ravel(), minlength=n)


def steady(values):
    return np.all((values > 0.5) & (values < 1.5)) and values.std() < 0.1


@dataclass
class Territories:
    labels: np.ndarray
    inside: np.ndarray
    weights: np.ndarray
    count: int
    role: int
    fraction: float

    @classmethod
    def learn(cls, net, train, valid):
        if not len(train) or not len(valid):
            return None
        z = softmaps(net, train)
        reg = max(regions(z), key=lambda r: np.isin(r[2], r[3]).sum(), default=None)
        if reg is None:
            return None
        labels, core, c = cells(reg)
        labels = labels.astype(int)
        n = len(c)
        images = buildviews(train)
        table = invfit(images, labels, n)
        if table is None:
            return None
        for bank in (images, buildviews(valid)):
            counts = np.stack([totals(table[quantize(im)], labels, n) for im in bank])
            if not steady(counts):
                return None
        median = np.median(images, axis=0).astype("B")
        typical = np.median(median[core > 0], axis=0)
        distance = np.linalg.norm(median - typical, axis=-1)
        threshold, _ = cv.threshold(
            distance.clip(0, 255).astype("B"), 0, 255, cv.THRESH_OTSU
        )
        inside = distance < threshold
        if not inside.any():
            return None
        return cls(labels, inside, table, n, reg[0], reg[1])

    def predict(self, image, partial=True):
        a = cv.resize(image, self.labels.shape[::-1], interpolation=cv.INTER_AREA)
        mass = self.weights[quantize(a)]
        amounts = totals(mass, self.labels, self.count)
        return paint(self.labels, self.inside, mass, amounts, image.shape[:2], partial)


def paint(labels, inside, mass, amounts, shape, partial=True):
    empty = amounts < (0.25 if partial else 0.5)
    changed = (amounts < 0.5) | (amounts > 1.5)
    mask = (empty[labels] & inside) | ((changed & ~empty)[labels] & (mass > 0))
    return cv.resize(mask.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST) > 0


@dataclass
class Inspector:
    layout: Territories | None
    prior: tally.Composition | None
    detail: pigment.Detail

    @classmethod
    def learn(cls, sources, images, valid, seed):
        def grid(ims):
            return torch.from_numpy(np.stack([at.patches(im) for im in ims]))

        banks = [grid(a) for a in sources]
        encoder = at.train(banks, seed)
        layout = Territories.learn(encoder, images, valid)
        prior = (
            None
            if layout
            else tally.Composition.fit(encoder, banks, grid(images), grid(valid), seed)
        )
        detail = pigment.Detail.learn(
            [pigment.sample(a, seed) for a in sources], images, valid, seed
        )
        return cls(layout, prior, detail)

    def predict(self, image):
        base = (self.layout or self.prior).predict(image)
        return base | dict(self.detail.options(image)).get("network", False)
