"""Find a small pattern that predicts a surrounding appearance group."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from torch import nn

from . import shared_casing


def register(image):
    h, w = image.shape[:2]
    x = cv.resize(image, (w // 4, h // 4), interpolation=cv.INTER_AREA).astype("f")
    border = np.concatenate([x[0], x[-1], x[:, 0], x[:, -1]])
    d = np.linalg.norm(x - np.median(border, axis=0), axis=2)
    coords = np.nonzero(d > 0.13 * np.percentile(d, 95))
    if not len(coords[0]):
        return x, (0, 0)
    shift = np.rint(
        np.array(x.shape[:2]) / 2
        - 0.5
        - [np.mean(np.percentile(v, [1, 99])) for v in coords]
    ).astype(int)
    return np.roll(x, shift, axis=(0, 1)), shift


def groups(x):
    if len(x) < 3:
        return None
    tree = linkage(x.mean((1, 2)), method="ward")
    n = min(8, len(tree))
    ratios = tree[-n + 1 :, 2] / np.maximum(tree[-n:-1, 2], 1e-6)
    if max(ratios) < 3:
        return None
    ids = fcluster(tree, n - int(ratios.argmax()), criterion="maxclust") - 1
    if np.bincount(ids).min() < len(x) * 0.08 or ids.max() < 1:
        return None
    return ids


def parts(spread):
    level = cv.threshold(spread.astype("B"), 0, 255, cv.THRESH_OTSU)[0]
    _, labels, stats, centers = cv.connectedComponentsWithStats(
        (spread > 0.75 * level).astype("B")
    )
    order = 1 + np.argsort(-stats[1:, 4])
    if len(order) < 2 or level < 1:
        return None
    outer = order[0]
    hull = cv.convexHull(np.argwhere(labels == outer)[:, ::-1].astype("i"))
    for i in order[1:]:
        _x, _y, w, h, area = stats[i]
        if (
            area < 0.01 * stats[outer, 4]
            or area > 0.2 * stats[outer, 4]
            or cv.pointPolygonTest(hull, tuple(centers[i]), False) <= 0
        ):
            continue
        r = int(np.ceil(max(w, h) / 2))
        a, b = np.rint(centers[i]).astype(int)
        pad = int(np.ceil(1.6 * r))
        if min(a, b, spread.shape[1] - a, spread.shape[0] - b) < pad or r < 3:
            continue
        contours = cv.findContours(
            (spread > 0.22 * level).astype("B"),
            cv.RETR_EXTERNAL,
            cv.CHAIN_APPROX_SIMPLE,
        )[0]
        body = (
            cv.fillConvexPoly(
                np.zeros_like(labels),
                cv.convexHull(max(contours, key=cv.contourArea)),
                1,
            )
            > 0
        )
        return (
            (slice(b - pad, b + pad), slice(a - pad, a + pad)),
            r,
            body & (spread > 0.22 * level),
            spread > level,
        )
    return None


def classifier(patches, ids, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(3, 12, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 16, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool2d(3),
            nn.Flatten(),
            nn.Linear(144, int(ids.max()) + 1),
        )
        x = torch.tensor(patches.transpose(0, 3, 1, 2) / 255)
        y = torch.tensor(ids, dtype=torch.long)
        opt = torch.optim.Adam(net.parameters(), lr=0.01)
        for _ in range(90):
            offset = tuple(torch.randint(-2, 3, (2,)).tolist())
            loss = nn.functional.cross_entropy(
                net(torch.roll(x, offset, dims=(2, 3))), y
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@dataclass
class Variants:
    net: nn.Module
    crop: tuple
    labels: np.ndarray
    examples: np.ndarray
    means: np.ndarray
    context: np.ndarray
    region: np.ndarray
    limit: float
    local_limit: float

    @classmethod
    def learn(cls, images, valid, seed):
        if not len(valid) or len(images) < 3:
            return None
        x = np.stack([register(im)[0] for im in images])
        ids = groups(x)
        if ids is None:
            return None
        means = np.stack([x[ids == i].mean(0) for i in np.unique(ids)])
        found = parts(means.std(0).max(2))
        if found is None:
            return None
        crop, r, region, context = found
        context[crop] = False
        if not context.any():
            return None
        patches = x[(slice(None), *crop)]
        p = patches.shape[1] // 2
        examples = patches[:, p - r : p + r, p - r : p + r].copy()
        net = classifier(patches, ids, seed)
        model = cls(net, crop, ids, examples, means[:, context], context, region, 0, 0)
        scores = [model.scores(register(im)[0]) for im in valid]
        if np.mean([g == n == t for g, n, t, _, _ in scores]) < 0.95:
            return None
        model.limit = 1.25 * max(s[3] for s in scores)
        model.local_limit = 2 * max(s[4] for s in scores)
        return model

    @torch.no_grad()
    def scores(self, x):
        patch = x[self.crop]
        distances = np.median(
            np.linalg.norm(self.means - x[self.context], axis=2), axis=1
        )
        local = self.net(torch.tensor(patch.transpose(2, 0, 1)[None] / 255))
        residual = np.array(
            [cv.matchTemplate(patch, t, cv.TM_SQDIFF).min() for t in self.examples]
        )
        return (
            distances.argmin(),
            int(local.argmax()),
            self.labels[residual.argmin()],
            distances.min(),
            np.sqrt(max(0, residual.min()) / self.examples[0].size),
        )

    def options(self, image, prior):
        x, shift = register(image)
        g, n, t, d, e = self.scores(x)
        mask = cv.resize(
            np.roll(self.region, -np.array(shift), axis=(0, 1)).astype("B"),
            prior.shape[::-1],
            interpolation=cv.INTER_NEAREST,
        ).astype(bool)
        supported = d <= self.limit and e <= self.local_limit
        return {
            "prior": prior,
            "network": mask if supported and g != n else prior,
            "template": mask if supported and g != t else prior,
            "complete": mask if supported and g != n and n == t else prior,
        }


@dataclass
class Inspector:
    base: shared_casing.Inspector
    variants: Variants | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            shared_casing.Inspector.learn(sources, images, valid, seed),
            Variants.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.variants is None
            else self.variants.options(image, prior)["complete"]
        )
