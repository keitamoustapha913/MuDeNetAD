"""Learn foreground from landmark proximity and compare local cross sections."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn


def field(im):
    x = im.astype("f") / 255
    gray = cv.cvtColor(x, cv.COLOR_BGR2GRAY)
    out = [x, gray[:, :, None]]
    for k in [3, 9, 21]:
        z = cv.blur(x, (k, k))
        dev = np.sqrt(np.maximum(0, cv.blur(x * x, (k, k)) - z * z))
        out.extend([z, dev])
    return np.concatenate(out, axis=2)[::3, ::3].copy()


def fit(train, rows, r, s):
    """Sample balanced near and distant points. Leave the uncertain rim unlabeled."""
    rng = np.random.default_rng(s)
    X = []
    Y = []
    for im, row in zip(train, rows, strict=True):
        f = field(im)
        y, x = np.mgrid[: len(f), : f.shape[1]]
        d = np.linalg.norm(
            np.stack([x, y], 2)[:, :, None] * 3 - row[None, None, :-1, :2], axis=3
        ).min(2)
        for a, m in enumerate([d > 2 * r, d < r * 0.42]):
            ids = rng.choice(np.flatnonzero(m), 128)
            X.append(f.reshape(-1, f.shape[2])[ids])
            Y.extend([a] * len(ids))
    x = torch.from_numpy(np.concatenate(X))
    y = torch.tensor(Y).float()
    torch.manual_seed(s)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 32),
        nn.SiLU(),
        nn.Linear(32, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for i in range(650):
        ids = torch.randint(len(x), (512,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[ids]).flatten(), y[ids]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


@torch.no_grad()
def parts(net, im, r):
    z = net(torch.from_numpy(field(im))).numpy()[:, :, 0]
    m = cv.resize(z, (im.shape[1], len(im))) > 0
    k = max(1, round(r * 0.27))
    mask = cv.morphologyEx(np.uint8(m), cv.MORPH_CLOSE, np.ones((k, k), "uint8"))
    mask = cv.morphologyEx(
        mask, cv.MORPH_OPEN, np.ones((2 * k + 1, 2 * k + 1), "uint8")
    )
    for c in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]:
        if cv.contourArea(c) < r * r * 0.4:
            continue
        yield cv.boxPoints(cv.minAreaRect(c))


def profile(im, box, axis):
    """Read each strip from the outer edge toward the other expected component."""
    edges = np.roll(box, -1, axis=0) - box
    unit = edges / np.maximum(np.linalg.norm(edges, axis=1, keepdims=True), 1)
    j = np.argmax(unit @ axis)
    along = edges[j]
    across = edges[(j + 1) % 4]
    w, h = np.rint([np.linalg.norm(along), np.linalg.norm(across)]).astype(int).clip(2)
    a, b = np.meshgrid(np.linspace(-0.4, 0.4, 32), np.linspace(-0.5, 0.5, h))
    points = box.mean(0) + a[..., None] * along + b[..., None] * across
    z = cv.remap(im, np.float32(points), None, cv.INTER_LINEAR).astype("f")
    rows = z.reshape(h, 4, 8, 3).mean(2).reshape(h, 12)
    return cv.blur(rows, (1, max(1, round(w * 0.25)))), across


def paint(mask, box, across, selected):
    """Project contiguous runs of anomalous rows back onto the image."""
    n = len(selected)
    starts = np.flatnonzero(np.diff(np.r_[0, selected, 0]))
    for start, stop in starts.reshape(-1, 2):
        delta = (box - box.mean(0)) @ across > 0
        corners = box + np.where(delta, stop / n - 1, start / n)[:, None] * across
        cv.fillConvexPoly(mask, np.rint(corners).astype("i"), 1)


@dataclass
class LandmarkSurface:
    net: nn.Module
    radius: float
    reference: np.ndarray
    limit: float
    centers: np.ndarray
    average: float

    @classmethod
    def learn(cls, train, val, rows, r, seed):
        # Two expected landmarks and one spare proposal per image.
        if rows.shape[1] != 3 or r <= 0:
            return None
        delta = rows[:, 0, :2] - rows[:, 1, :2]
        axis = np.linalg.svd(delta, full_matrices=False)[2][0]
        if np.min(np.abs(delta @ axis)) < 4 * r:
            return None
        with torch.random.fork_rng(devices=[]):
            net = fit(train, rows, r, seed)

        points = rows[:, :-1, :2]
        order = np.argsort(points @ axis, axis=1)
        centers = np.take_along_axis(points, order[..., None], axis=1).mean(0)

        def features(images):
            for im in images:
                boxes = list(parts(net, im, r))
                if len(boxes) == 2:
                    for box in boxes:
                        yield profile(im, box, centers.mean(0) - box.mean(0))[0]

        refs = list(features(train))
        cal = list(features(val))
        # Each qualifying view contributes two profiles. Require 95% coverage.
        if len(refs) < 1.9 * len(train) or len(cal) < 1.9 * len(val):
            return None
        model = cls(net, r, np.concatenate(refs)[::10], 0.0, centers, 0.0)
        model.limit = float(max(model.distance(x).max() for x in cal))
        model.average = float(max(model.distance(x).mean() for x in cal))
        return model

    def distance(self, z):
        return cdist(z, self.reference).min(1)

    def masks(self, im, prior):
        boxes = list(parts(self.net, im, self.radius))
        extra = np.zeros(im.shape[:2], "uint8")
        local = extra.copy()
        entire = extra.copy()
        mixed = extra.copy()
        if len(boxes) > 2:
            _, used = linear_sum_assignment(
                cdist(self.centers, np.stack([b.mean(0) for b in boxes]))
            )
            for i, b in enumerate(boxes):
                if i not in used:
                    cv.fillConvexPoly(extra, np.rint(b).astype("i"), 1)
        if len(boxes) == 2:
            for b in boxes:
                z, across = profile(im, b, self.centers.mean(0) - b.mean(0))
                d = self.distance(z)
                if d.max() > self.limit:
                    cv.fillConvexPoly(entire, np.rint(b).astype("i"), 1)
                    paint(local, b, across, d > self.limit * 0.5)
                    if d.mean() > self.average:
                        cv.fillConvexPoly(mixed, np.rint(b).astype("i"), 1)
                    else:
                        paint(mixed, b, across, d > self.limit * 0.5)

        def choose(m):
            return m.astype(bool) if m.any() else prior

        return {
            "prior": prior,
            "extra": choose(extra),
            "entire": choose(extra | entire),
            "local": choose(extra | local),
            "mixed": choose(extra | mixed),
        }
