"""Learn regions by where normal patches could plausibly have come from."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def inputs(im):
    x = cv.resize(im, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA).astype("f")
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    detail = [
        cv.resize(
            abs(g - cv.blur(g, (n, n))), x.shape[1::-1], interpolation=cv.INTER_AREA
        )
        for n in (3, 9, 23)
    ]
    x = np.dstack([x, *detail])
    return np.dstack([cv.blur(x, (n, n)) for n in (5, 13)])


def fit(x, seed):
    _, h, w, c = x.shape
    a = x.mean((0, 1, 2), dtype=np.float64).astype("f")
    b = x.std((0, 1, 2), dtype=np.float64).astype("f") + 0.01
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(c, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 64)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    y, u = np.indices((h, w))
    t = torch.LongTensor((y * 8 // h * 8 + u * 8 // w).ravel())
    z = torch.from_numpy((x - a) / b).view(-1, c)
    for _ in range(900):
        j = torch.randint(len(z), (1024,))
        loss = nn.functional.cross_entropy(net(z[j]), t[j % (h * w)])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), a, b


def cluster(samples, count, attempts=3):
    return cv.kmeans(
        samples, count, None, (3, 50, 0.001), attempts, cv.KMEANS_PP_CENTERS
    )[1:]


def mix(v):
    u = v[:, :, :3]
    return np.dstack([u / 100, u / (u.sum(-1, keepdims=True) + 1) * 5])


def density(m, region, d):
    u = m[region]
    k = (2 * u @ d.T - (d * d).sum(1)).argmax(1)
    temp = np.zeros((*region.shape, len(d)), np.float32)
    temp[region] = np.eye(len(d))[k]
    return (cv.blur(temp, (9, 9)) ** 2).sum((0, 1))


@dataclass
class PatchOrigin:
    net: nn.Module
    center: np.ndarray
    scale: np.ndarray
    labels: np.ndarray
    codes: np.ndarray
    colors: list
    coverage: np.ndarray
    minima: np.ndarray
    reliable: float
    variable: np.ndarray

    @classmethod
    @torch.no_grad()
    def learn(cls, train, val, seed, *, region_attempts=3):
        x = np.stack([inputs(im) for im in train[::4]])
        with torch.enable_grad():
            net, a, b = fit(x, seed)
        mu = np.mean(
            [net(torch.from_numpy((v - a) / b)).softmax(-1).numpy() for v in x[::3]], 0
        )
        cv.setRNGSeed(seed)
        labels, c = cluster(np.sqrt(mu.reshape(-1, 64)), 4, region_attempts)
        labels = labels.reshape(mu.shape[:2])
        c = c / np.linalg.norm(c, axis=1, keepdims=True)
        rng = np.random.default_rng(seed)
        v = np.stack([mix(im) for im in x])
        colors = []
        for j in range(len(c)):
            p = v[:, labels == j].reshape(-1, 6)
            colors.append(cluster(p[rng.choice(len(p), 30000)], 12)[1])
        # Changing groups of patches should vary more between photographs
        # than the fine texture discarded by local averaging.
        temporal = x[..., :3].var(0).mean(-1)
        detail = ((x[..., :3] - x[..., 6:9]) ** 2).mean((0, 3))
        variable = np.array(
            [
                temporal[labels == j].mean() > 2 * detail[labels == j].mean()
                for j in range(len(c))
            ]
        )
        model = cls(net, a, b, labels, c, colors, None, None, 0.0, variable)
        scores = np.stack([model.measure(inputs(im))[1] for im in val])
        model.reliable = float(scores.min(1).mean())
        model.coverage = scores.min(0) - 3 * scores.std(0)
        if model.active:
            masses = np.stack(
                [model.mass(inputs(im)) for images in (train, val) for im in images]
            )
            model.minima = masses.min(0)
        return model

    @property
    def active(self):
        return self.reliable > 0.90

    def mass(self, v):
        m = mix(v)
        return np.stack(
            [density(m, self.labels == j, d) for j, d in enumerate(self.colors)]
        )

    @torch.no_grad()
    def measure(self, v):
        probs = (
            self.net(torch.from_numpy((v - self.center) / self.scale))
            .softmax(-1)
            .numpy()
        )
        y = (np.sqrt(probs) @ self.codes.T).argmax(2)
        return y, np.array(
            [(y[self.labels == j] == j).mean() for j in range(len(self.codes))]
        )

    def masks(self, image, prior):
        if not self.active:
            return {}
        v = inputs(image)
        y, score = self.measure(v)
        misplaced = (score < self.coverage)[self.labels] & (y != self.labels)
        low = ((self.mass(v) + 0.1) / (self.minima + 0.1)).min(1)
        lost = (low < 0.5) & (score >= self.coverage)

        def resize(mask):
            return (
                cv.resize(
                    np.uint8(mask), image.shape[1::-1], interpolation=cv.INTER_NEAREST
                )
                > 0
            )

        local = resize(misplaced)
        absent = np.zeros_like(prior)
        for j in np.flatnonzero(lost & self.variable):
            region = resize(self.labels == j)
            if not (prior & region).any():
                absent |= region
        return {
            "origin": prior | local,
            "mixture": prior | resize(misplaced | lost[self.labels]),
            "variable": prior | local | absent,
        }


def appearances(image, row, radius):
    from .nested import describe

    return describe(
        image, np.column_stack((row[:-1, :2], np.full(len(row) - 1, radius)))
    )


@dataclass
class RegionInventory:
    net: nn.Module
    radius: float
    region: np.ndarray
    vacancy: object

    @classmethod
    def learn(cls, origin, train, val, rows, seed, vacancy):
        from .nested import CountNet

        if not origin.active or not 1 < len(vacancy.masks) <= 8:
            return None
        shape = train.shape[1:3]
        labels = cv.resize(
            origin.labels.astype("uint8"), shape[::-1], interpolation=cv.INTER_NEAREST
        )
        x, y = np.int32(rows["train"][:, :-1, :2]).transpose(2, 0, 1)
        roles = labels[y, x]
        j = np.bincount(roles.ravel()).argmax()
        if not origin.variable[j] or (roles == j).all(1).mean() < 0.95:
            return None
        radius = float(rows["radius"]) * max(shape) / 96

        def features(images, group):
            return np.stack(
                [
                    appearances(im, row, radius)
                    for im, row in zip(images, rows[group], strict=True)
                ]
            )

        with torch.random.fork_rng(devices=[]):
            net = CountNet.discover(features(train, "train"), seed)
        if net is None:
            return None
        kinds, _ = net.identify(features(val, "val"))
        counts = np.eye(len(net.expected))[kinds].sum(1)
        if (counts == net.expected).all(1).mean() < 0.95:
            return None
        return cls(net, radius, labels == j, vacancy)

    def predict(self, image, row):
        if (row[:-1, 2] < self.vacancy.threshold).any():
            return None
        kinds, margin = self.net.identify(appearances(image, row, self.radius)[None])
        kinds = kinds[0]
        counts = np.bincount(kinds, minlength=len(self.net.expected))
        surplus = counts[kinds] > self.net.expected[kinds]
        if not surplus.any():
            return None
        if surplus.all():
            return self.region, margin[0]
        template = np.mean(self.vacancy.masks, axis=0) >= 0.5
        mask = np.zeros_like(self.region)
        for center in row[:-1, :2][surplus]:
            mask |= self.vacancy.project(image.shape[:2], center, template)
        return mask & self.region, margin[0]


def combine(origin, inventory, image, row, prior):
    """Preserve prior alarms and compare confidence rules for type exchanges."""
    if not origin.active:
        return {
            key: prior
            for key in ("origin", "mixture", "variable", "open", "strict", "inventory")
        }
    masks = origin.masks(image, prior)
    event = inventory.predict(image, row) if inventory else None
    for key, ratio in (("open", 0.0), ("strict", 1.0), ("inventory", 0.5)):
        masks[key] = masks["variable"]
        if event is not None and event[1] >= inventory.net.limit * ratio:
            masks[key] = masks["origin"] | event[0]
    return masks
