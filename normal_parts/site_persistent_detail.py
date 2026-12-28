"""Find disappearing details without supplying their positions or orientations."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .neighbor_strip import gray
from .trellis import corners, register, warp


def contrast(image):
    x = image.astype("f")
    return x - cv.blur(x, (25, 25))


def encode(a, mode):
    u, v, t, d, y, x, w, l, h = a.T
    if mode in ("signed", "paired"):
        return np.stack(
            [abs(u), v, d, y, x, (t - w) * np.sign(u), np.where(u > 0, t - h, l - t)],
            axis=1,
        )
    u = abs(u)
    if mode == "contrast":
        return np.stack([u, v, y, x], axis=1)
    gap = np.maximum(0, np.maximum(l - t, t - h))
    return np.stack([u, v, d, y, x, abs(w - t), gap], axis=1)


@dataclass
class Reference:
    template: np.ndarray
    points: np.ndarray | None
    typical: np.ndarray
    deviation: np.ndarray
    spread: np.ndarray

    @classmethod
    def learn(cls, images):
        frames = [gray(im) for im in images[::4]]
        template = np.uint8(np.median(frames, axis=0))
        for _ in range(2):
            pts = corners(template)
            aligned = [warp(x, register(template, x, pts)) for x in frames]
            template = np.uint8(np.median(aligned, axis=0))
        pts = corners(template)
        train = np.stack([warp(x, register(template, x, pts)) for x in frames])
        base = np.stack([contrast(x) for x in train])
        typical = np.median(base, axis=0)
        deviation = np.median(abs(base - typical), axis=0)
        spread = np.median(abs(train - template.astype("f")), axis=0)
        return cls(template, pts, typical, deviation, spread), train

    def align(self, image):
        x = gray(image)
        mat = register(self.template, x, self.points)
        return warp(x, mat), mat

    def features(self, image):
        x = contrast(image)
        kernel = np.ones((7, 7), "B")
        sign = self.typical > 0
        y = np.where(sign, cv.dilate(x, kernel), -cv.erode(x, kernel))
        return (
            np.stack(
                [
                    self.typical,
                    self.deviation,
                    self.template,
                    self.spread,
                    y,
                    np.where(sign, x, -x),
                    image,
                    cv.erode(image, kernel),
                    cv.dilate(image, kernel),
                ],
                axis=-1,
            ).astype("f")
            / 64
        )

    def examples(self, train, seed, mode):
        rng = np.random.default_rng(seed)
        bank = []
        for im in train:
            x = self.features(im).reshape(-1, 9)
            a = x[rng.choice(len(x), 4096)]
            b = x[rng.choice(len(x), 4096)]
            strength = abs(a[:, 0])
            valid = (strength > a[:, 1]) & (b[:, 4] < strength / 2)
            if mode in ("signed", "paired"):
                valid &= a[:, 0] * b[:, 0] > 0
                candidates = valid.copy()
                valid &= (a[:, 2] - b[:, 6]) * np.sign(a[:, 0]) > strength / 2
            elif mode == "absolute":
                valid &= abs(b[:, 6] - a[:, 2]) > strength / 2
            c = a[valid].copy()
            c[:, 4:] = b[valid, 4:]
            if mode == "paired":
                neg = candidates & ~valid
                counter = a[neg].copy()
                counter[:, 4:] = b[neg, 4:]
                a = np.concatenate([a, counter])
            bank.append((encode(a, mode), encode(c, mode)))
        return [torch.from_numpy(np.concatenate(z)) for z in zip(*bank, strict=True)]


def fit(bank, seed, steps=500):
    if not len(bank[1]):
        return None
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(bank[0].shape[1], 16),
            nn.SiLU(),
            nn.Linear(16, 8),
            nn.SiLU(),
            nn.Linear(8, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        labels = torch.arange(1024).ge(512).float()
        for _ in range(steps):
            batch = torch.cat([v[torch.randint(len(v), (512,))] for v in bank])
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(batch).flatten(), labels
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def logits(features, net, mode):
    selected = abs(features[:, :, 0]) > features[:, :, 1]
    result = np.full(selected.shape, -np.inf, "f")
    if net is not None:
        x = torch.from_numpy(encode(features[selected], mode))
        result[selected] = net(x).numpy().ravel()
    return result


def direct(features):
    u, v, y = abs(features[:, :, 0]), features[:, :, 1], features[:, :, 4]
    return np.minimum(u, u - y) > 4 * (v + 5 / 64)


def regions(mask):
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype("B"))
    area = stats[:, cv.CC_STAT_AREA]
    area[0] = 0
    return area, labels


def project(components, mat, limit, margin=0, extension=None):
    area, labels = components
    mask = np.uint8(area[labels] > limit)
    if extension is not None and mask.any():
        _, segments = extension
        touching = np.unique(segments[mask > 0])
        mask[np.isin(segments, touching[touching > 0])] = 1
    if margin:
        size = 2 * margin + 1
        mask = cv.dilate(mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size)))
    return cv.warpAffine(mask, mat, mask.shape[::-1], flags=cv.INTER_NEAREST) > 0


@dataclass
class Detail:
    reference: Reference
    mode: str
    model: nn.Module | None
    limit: int = 0

    @classmethod
    def learn(cls, ref, train, seed, mode="paired"):
        if mode not in ("direct", "signed", "paired", "contrast", "absolute"):
            raise ValueError(mode)
        net = None if mode == "direct" else fit(ref.examples(train, seed, mode), seed)
        return cls(ref, mode, net)

    def components(self, features):
        if self.mode == "direct":
            return regions(direct(features))
        return regions(logits(features, self.model, self.mode) > 0)

    def predict(self, image, prior):
        if prior.any():
            return prior
        aligned, mat = self.reference.align(image)
        return project(
            self.components(self.reference.features(aligned)), mat, self.limit
        )


def calibrate(models, validation):
    ref = models[0].reference
    for model in models:
        if model.reference is not ref:
            raise ValueError("Calibration requires a shared reference")
        model.limit = 0
    for image in validation:
        aligned, _ = ref.align(image)
        features = ref.features(aligned)
        for model in models:
            model.limit = max(model.limit, int(model.components(features)[0].max()))


def supported(shape, mat):
    """Retain the full 25-pixel contrast window at every 7-pixel search offset."""
    valid = warp(np.full(shape, 255, "B"), mat)
    return (
        cv.erode(
            valid, np.ones((31, 31), "B"), borderType=cv.BORDER_CONSTANT, borderValue=0
        )
        == 255
    )


@dataclass
class NeuralDetail:
    reference: Reference
    model: nn.Module | None
    cutoff: float
    limit: int = 0

    @classmethod
    def learn(cls, ref, train, seed):
        bank = ref.examples(train, seed, "paired")
        net = fit(bank, seed)
        limit = (
            np.inf
            if net is None
            else float(np.quantile(net(bank[0]).detach().numpy(), [0.999])[0])
        )
        return cls(ref, net, max(0.0, limit))

    def scores(self, features, valid):
        values = logits(features, self.model, "paired")
        values[~valid] = -np.inf
        return values

    def outline(self, values, mat):
        return project(
            regions(values > self.cutoff),
            mat,
            self.limit,
            extension=regions(values > 0),
        )

    def predict(self, image, prior):
        if prior.any():
            return prior
        x, mat = self.reference.align(image)
        return self.outline(
            self.scores(self.reference.features(x), supported(x.shape, mat)), mat
        )


def calibrate_neural(models, images):
    ref = models[0].reference
    for model in models:
        if model.reference is not ref:
            raise ValueError("Calibration requires a shared reference")
        model.limit = 0
    for im in images:
        x, mat = ref.align(im)
        valid = supported(x.shape, mat)
        features = ref.features(x)
        for model in models:
            areas, _ = regions(model.scores(features, valid) > model.cutoff)
            model.limit = max(model.limit, int(areas.max()))


def unexplained(mask, contents):
    """Retain separate warnings unless moving material covers most of the region."""
    if not mask.any():
        return mask
    area, labels = regions(mask)
    covered = np.bincount(labels[contents], minlength=len(area))
    return (area > 0)[labels] & (2 * covered <= area)[labels]
