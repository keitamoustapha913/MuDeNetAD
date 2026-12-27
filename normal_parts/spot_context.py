"""Learn which local shadows are unusual for each discovered component type."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .patch_origin import appearances
from .rim import segment
from .surface_relief import crops

MODES = ("raw", "relative", "ratio")


def peaks(im):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    a = cv.GaussianBlur(g, (9, 9), 2)
    d = cv.blur(g, (27, 27)) - a
    d[((np.indices(d.shape) - 63.5) ** 2).sum(0) > 46**2] = -1000
    y, x = np.where((d == cv.dilate(d, np.ones((13, 13), "uint8"))) & (d > 4))
    j = d[y, x].argsort()[::-1][:6]
    return np.stack([x[j], y[j], d[y[j], x[j]]], 1)


def patch(im, p):
    return cv.getRectSubPix(im, (41, 41), tuple(map(float, p[:2])))


def synthesize(x, seed, *, return_masks=False):
    masks = []
    rng = np.random.default_rng(seed)
    y, u = np.indices((41, 41), "f") - 20
    out = []
    for a in x:
        t = rng.uniform(-np.pi, np.pi)
        h = u * np.cos(t) + y * np.sin(t) + rng.normal() * 2
        v = y * np.cos(t) - u * np.sin(t) + rng.normal() * 2
        r = rng.uniform(6, 17)
        rough = cv.resize(rng.standard_normal((10, 10)).astype("f"), (41, 41))
        d = np.hypot(h, v * rng.uniform(1, 2.1)) / r + rough * rng.uniform(0, 0.14)
        shade = (1 - d.clip(0, 1) ** 2) ** rng.uniform(0.2, 2)
        if return_masks:
            masks.append(d < 1)
        change = (a.astype("f") - rng.uniform(0, 45)) * rng.uniform(
            0.25, 0.85
        ) + rng.normal(0, 8, 3)
        out.append(np.uint8((a - change * shade[..., None]).clip(0, 255)))
    if return_masks:
        return np.stack(out), np.stack(masks)
    return np.stack(out)


def rings(x):
    r = np.hypot(*(np.indices((41, 41)) - 20))

    def sample(u):
        return np.stack(
            [
                np.column_stack(
                    [f(u[:, (r >= i) & (r < i + 4)], axis=1) for f in (np.mean, np.std)]
                )
                for i in [0, 4, 8, 12]
            ],
            1,
        )

    return np.concatenate([sample(u) for u in np.array_split(x, 1 + len(x) // 2048)])


def features(a, mode):
    d = a[:, 1:, :3] - a[:, :1, :3]
    s = a[:, :, 3:]
    if mode == "raw":
        return a.reshape(len(a), -1) / 100
    if mode == "relative":
        return np.hstack([d.reshape(len(a), -1), s.reshape(len(a), -1)]) / 30
    return np.concatenate(
        [
            d / (s[:, 1:] + 5),
            d.std(2, keepdims=True) / (s[:, 1:].mean(2, keepdims=True) + 5),
        ],
        2,
    ).reshape(len(a), -1)


def fit(a, b, mode, seed, steps=600):
    torch.manual_seed(seed)
    feat = torch.tensor(features(np.concatenate([a, b]), mode), dtype=torch.float32)
    net = nn.Sequential(
        nn.Linear(feat.shape[1], 32),
        nn.SiLU(),
        nn.Linear(32, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.007)
    for _ in range(steps):
        ids = torch.cat(
            [torch.randint(len(a), (256,)), torch.randint(len(b), (64,)) + len(a)]
        )
        z = net(feat[ids]).flatten()
        loss = (
            nn.functional.softplus(z[:256]).topk(64).values.mean()
            + nn.functional.softplus(-z[256:]).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def spots(image, row, inventory, radius):
    ids = inventory.identify(appearances(image, row, radius)[None])[0][0]
    scale = max(2, round(radius)) / 64
    for im, kind, center in zip(
        crops(image, row[:-1], radius), ids, row[:-1, :2], strict=True
    ):
        for p in peaks(im):
            yield patch(im, p), kind, center + (p[:2] - 63.5) * scale


@torch.no_grad()
def score(net, values, mode):
    return (
        net(torch.tensor(features(values, mode), dtype=torch.float32)).flatten().numpy()
    )


@dataclass
class SpotContext:
    inventory: object
    radius: float
    models: dict
    limits: dict

    @classmethod
    def learn(cls, inventory, radius, train, val, rows, seed, *, controls=False):
        def collect(images, key):
            return [
                (a, k)
                for im, row in zip(images, rows[key], strict=True)
                for a, k, _ in spots(im, row, inventory, radius)
            ]

        samples = collect(train, "train")
        n = len(samples)
        if not n:
            return None
        samples.extend(collect(val, "val"))
        patches, ids = zip(*samples, strict=True)
        a = np.stack(patches)
        ids = np.asarray(ids)
        types = range(len(inventory.expected))
        if any(not (ids[:n] == k).any() for k in types):
            return None
        values = rings(a)
        edited = rings(synthesize(a[:n], seed))
        models = {}
        limits = {}
        with torch.random.fork_rng(devices=[]):
            for mode in MODES if controls else MODES[1:]:
                net = fit(values[:n], edited, mode, seed)
                logits = score(net, values, mode)
                models[mode] = net
                limits[mode] = np.array([logits[ids == k].max() for k in types])
        return cls(inventory, radius, models, limits)

    def proposals(self, image, row):
        found = list(spots(image, row, self.inventory, self.radius))
        if not found:
            return {}
        patches, ids, centers = zip(*found, strict=True)
        values = rings(np.stack(patches))
        out = {}
        size = max(1, round(self.radius * 20 / 64))
        pad = max(1, round(self.radius * 2 / 64))
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * pad + 1,) * 2)
        for mode, net in self.models.items():
            margins = score(net, values, mode) - self.limits[mode][list(ids)]
            if margins.max() <= 0:
                continue
            center = np.rint(centers[margins.argmax()]).astype(int)
            disk, color = segment(image, center, size)
            out[mode] = color
            if mode == "raw":
                continue
            padded = cv.dilate(np.uint8(color), kernel) > 0
            for key, mask in [("disk", disk), ("color", color), ("padded", padded)]:
                out[key] = out.get(key, False) | mask
        return {k: v for k, v in out.items() if v.any()}


@dataclass
class SpotDetector:
    prior: object
    detector: object = None
    model: SpotContext | None = None

    @classmethod
    def learn(cls, train, val, seed=42):
        from .component_context import ComponentContext
        from .edge_presence import EdgeDetector

        prior = EdgeDetector.learn(train, val, seed)
        stage = prior
        while not isinstance(stage, ComponentContext):
            stage = stage.prior
        scan = stage.logical
        if scan.route != "regions" or scan.inventory is None:
            return cls(prior)
        rows = {
            key: np.stack([np.column_stack(scan.detector.locate(im)) for im in images])
            for key, images in (("train", train), ("val", val))
        }
        inv = scan.inventory
        return cls(
            prior,
            scan.detector,
            SpotContext.learn(inv.net, inv.radius, train, val, rows, seed),
        )

    def predict(self, image):
        before = self.prior.predict(image)
        if self.model is None or before.any():
            return before
        row = np.column_stack(self.detector.locate(image))
        return self.model.proposals(image, row).get("color", before)
