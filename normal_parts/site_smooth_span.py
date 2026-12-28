"""Refine a local warning when a span has lost its usual surface texture."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .extent_dense import teachers
from .extent_sets import modes, proposals


def support(train):
    """Use the extent of reliable paired parts to exclude fixed enclosure edges."""
    sizes = modes([proposals(image) for image in train[::8]])
    if len(sizes) != 2:
        return None
    pairs = [p for image in train if (p := teachers(image, sizes)) is not None]
    if len(pairs) < 2:
        return None
    points = np.rint(np.stack(pairs).reshape(-1, 2)).astype("int32")
    region = np.zeros(train[0].shape[:2], "uint8")
    cv.fillConvexPoly(region, cv.convexHull(points), 1)
    return region > 0


def aligned(image, scale, region):
    rows = proposals(image)
    x, y = np.rint(rows[:, 2:4]).astype(int).T
    inside = region[y.clip(0, region.shape[0] - 1), x.clip(0, region.shape[1] - 1)]
    rows = rows[
        inside
        & (rows[:, 0] >= scale * 4)
        & (rows[:, 0] <= scale * 14)
        & (rows[:, 1] >= scale * 0.3)
        & (rows[:, 1] <= scale * 2.5)
    ]
    if not len(rows):
        return rows, np.empty((0, 33, 81), "uint8")
    axis = np.stack([np.cos(rows[:, 4]), np.sin(rows[:, 4])], 1)
    side = axis[:, ::-1] * [1, -1]
    v, u = np.mgrid[-16:17, -40:41]
    grid = rows[:, None, None, 2:4] + (
        axis[:, None, None] * u[..., None] * rows[:, 0, None, None, None] / 80
        + side[:, None, None] * v[..., None] * scale / 12
    )
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    patches = cv.remap(gray, grid.reshape(-1, 81, 2).astype("f"), None, cv.INTER_LINEAR)
    return rows, patches.reshape(len(rows), 33, 81)


def gradients(patches):
    center = patches[:, 11:22, 16:65]
    across = center.diff(dim=1).abs().mean((1, 2))
    along = center.diff(dim=2).abs().mean((1, 2))
    return torch.stack([across, along], 1)


def fit(patches, seed):
    """Simulate texture loss by mixing each row with its average along the span."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor(patches).float()
        net = nn.Sequential(
            nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        normal = gradients(x).log1p()
        mu = normal.mean(0)
        sd = normal.std(0).clamp(min=0.001)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(300):
            idx = torch.randint(len(x), (128,))
            u = x[idx]
            weight = torch.rand(len(u), 1, 1) * 0.4
            smooth = weight * u + (1 - weight) * u.mean(2, keepdim=True)
            data = torch.cat([normal[idx], gradients(smooth).log1p()])
            logits = net((data - mu) / sd).flatten()
            loss = F.binary_cross_entropy_with_logits(
                logits, (torch.arange(len(logits)) >= len(u)).float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), mu, sd


@torch.no_grad()
def scores(classifier, patches):
    if not len(patches):
        return np.empty(0)
    data = gradients(torch.tensor(patches).float())
    if classifier is None:
        return (data[:, 0] / (1 + data[:, 1])).numpy()
    net, mu, sd = classifier
    return net((data.log1p() - mu) / sd).flatten().numpy()


def select(prior, rows, values, limit):
    """Prefer the most overlap, breaking ties by the texture score."""
    best = prior
    covered = prior.sum() / 2
    for i in np.argsort(-values):
        if values[i] <= limit:
            break
        length, width, x, y, theta, _ = rows[i]
        corners = cv.boxPoints(((x, y), (length, width), np.rad2deg(theta)))
        mask = np.zeros(prior.shape, "uint8")
        cv.fillConvexPoly(mask, np.rint(corners).astype("int32"), 1)
        overlap = (mask & prior).sum()
        if overlap > covered:
            best = mask > 0
            covered = overlap
    return best


@dataclass
class SmoothSpan:
    scale: float
    region: np.ndarray
    classifier: tuple | None
    limit: float

    @classmethod
    def learn(cls, span, train, validation, seed, method):
        if method not in ("learned", "direct"):
            raise ValueError(method)
        if span is None or not len(train) or not len(validation):
            return None
        region = support(train)
        if region is None:
            return None
        scale = span.dense[3]
        classifier = None
        if method == "learned":
            patches = np.concatenate([aligned(im, scale, region)[1] for im in train])
            if len(patches) < 2:
                return None
            classifier = fit(patches, seed)
        limit = max(
            scores(classifier, aligned(im, scale, region)[1]).max(initial=0)
            for im in validation
        )
        return cls(scale, region, classifier, float(limit)) if limit > 0 else None

    def predict(self, image, prior):
        if not prior.any():
            return prior
        rows, patches = aligned(image, self.scale, self.region)
        return select(prior, rows, scores(self.classifier, patches), self.limit)
