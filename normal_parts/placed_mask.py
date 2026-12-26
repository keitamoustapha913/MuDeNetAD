"""Learn whether an elongated outline follows a continuous object."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .spill import components


def pose(mask):
    center, (w, h), angle = cv.minAreaRect(cv.findNonZero(np.uint8(mask)))
    theta = np.deg2rad(angle + (90 if h > w else 0))
    return (
        np.array(center),
        np.array([np.cos(theta), np.sin(theta)]),
        max(w, h),
        max(min(w, h), 1),
    )


def profile(gray, geometry):
    center, axis, length, width = geometry
    side = axis[::-1] * [1, -1]
    y, x = np.mgrid[-0.75:0.75:33j, -0.5:0.5:96j]
    grid = center + axis * length * x[..., None] + side * width * y[..., None]
    tile = cv.remap(
        gray, np.float32(grid), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT
    )
    detail = abs(tile - cv.GaussianBlur(tile, (0, 0), 1.5))
    rows = np.stack(
        [
            tile[8:-8].mean(0) - np.r_[tile[:4], tile[-4:]].mean(0),
            tile[8:-8].std(0),
            detail[8:-8].mean(0),
        ]
    )
    return np.percentile(
        rows.reshape(3, 12, 8).mean(2), [10, 25, 50, 75, 90], axis=1
    ).ravel()


def examples(train):
    for im, labels, stats, ids in components(train):
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
        for i in ids:
            center, axis, length, width = pose(labels == i)
            side = axis[::-1] * [1, -1]
            yield (
                length / width,
                [
                    profile(gray, (center + side * width * d, axis, length, width))
                    for d in (0, -1, 1)
                ],
            )


class Placement:
    @classmethod
    def learn(cls, train, val, seed):
        data = list(examples(train))
        if not data:
            return None
        ratios = np.array([r for r, _ in data])
        obj = cls()
        obj.aspect = float(
            np.exp(
                cv.threshold(np.uint16(100 * np.log(ratios)), 0, 1, cv.THRESH_OTSU)[0]
                / 100
            )
        )
        x = torch.tensor(
            np.array([a for r, a in data if r > obj.aspect]), dtype=torch.float32
        )
        if len(x) < 2:
            return None
        obj.mean = x.mean((0, 1))
        obj.std = x.std((0, 1)).clamp(min=1e-4)
        x = (x - obj.mean) / obj.std
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(x.shape[-1], 16), nn.SiLU(), nn.Linear(16, 1))
            opt = torch.optim.AdamW(net.parameters(), lr=0.005)
            for _ in range(400):
                idx = torch.randint(len(x), (128,))
                logits = net(x[idx]).squeeze(-1)
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, torch.tensor([1.0, 0.0, 0.0]).expand_as(logits)
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        obj.net = net.eval()
        held = np.array([a for r, a in examples(val) if r > obj.aspect])
        if not len(held):
            return None
        obj.held = obj.scores(held)
        return obj

    @torch.no_grad()
    def scores(self, rows):
        x = torch.tensor(rows, dtype=torch.float32)
        return self.net((x - self.mean) / self.std).squeeze(-1).numpy()

    def evaluate(self, im, masks):
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
        rows = []
        for m in masks:
            if not m.any():
                rows.append(None)
                continue
            geometry = pose(m)
            aspect = geometry[2] / geometry[3]
            rows.append([float(aspect), float(self.scores(profile(gray, geometry)))])
        return rows


def rivals(shared):
    areas = np.diag(shared)
    i, j = np.where(np.triu(3 * shared > areas[:, None] + areas[None, :], 1))
    disjoint = (
        shared[i][:, i] + shared[j][:, i] + shared[i][:, j] + shared[j][:, j] == 0
    )
    a, b = np.where(disjoint)
    return np.column_stack((i[a], j[a], i[b], j[b]))


def alternatives(shared, features, aspect):
    areas = np.diag(shared)
    for i, j, u, v in rivals(shared):
        if not all(features[k][0] > aspect and features[k][1] < 0 for k in (i, j)):
            continue
        if not all(features[k][0] <= aspect for k in (u, v)):
            continue
        if max(areas[u], areas[v]) >= min(areas[i], areas[j]):
            continue
        yield i, j, u, v


def review(masks, prior, features, aspect, stable):
    if not prior.any():
        return prior
    bits = np.int32(masks).reshape(len(masks), -1)
    shared = bits @ bits.T
    chosen = prior
    best = 0
    for i, j, u, v in alternatives(shared, features, aspect):
        if not all(
            3 * np.count_nonzero(masks[k] & prior) > prior.sum() + shared[k, k]
            for k in (i, j)
        ):
            continue
        if (prior & (masks[u] | masks[v])).any():
            continue
        if not (stable(u) or stable(v)):
            continue
        agreement = shared[u, v] / (shared[u, u] + shared[v, v] - shared[u, v])
        if agreement > best:
            chosen = masks[u] | masks[v]
            best = agreement
    return chosen


def consistent(row):
    a, b, c = row
    return 3 * c > a + b


class PlacementInspector:
    def __init__(self, prior, model):
        self.prior = prior
        self.route = prior.route
        self.model = model

    @classmethod
    def learn(cls, train, val, seed):
        from .shape_alarm import ShapeInspector

        prior = ShapeInspector.learn(train, val, seed)
        return cls(
            prior,
            Placement.learn(train, val, seed) if prior.route == "mobile" else None,
        )

    def predict(self, image):
        from functools import cache

        from .agreement_inspector import AgreementInspector, vote
        from .shift_probe import compare
        from .spatial_tip import find_stage

        prior = self.prior.predict(image)
        if self.model is None or not prior.any():
            return prior
        models = find_stage(self.prior, AgreementInspector).models
        masks = [m.predict(image) for m in models]
        if not np.array_equal(prior, vote(masks)):
            return prior

        @cache
        def stable(i):
            return consistent(compare(models[i], image, masks[i]))

        return review(
            masks, prior, self.model.evaluate(image, masks), self.model.aspect, stable
        )
