"""Learn which end of an unusually short part is likely to be missing material."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import site_bare_ends as ends
from .data import load_normals, read

POLICIES = ("inventory_conflicts", "both_ends", "learned_end")


def features(patches):
    """Describe the inward half of a normalized endpoint patch."""
    z = patches[:, :, 12:25, 24:38].astype("f") / 255
    return np.stack(
        [
            z.mean((2, 3)),
            z.std((2, 3)),
            z.max(2).mean(2),
            z.min(2).mean(2),
            (z > 0.95).mean((2, 3)),
            (z > 0.85).mean((2, 3)),
            np.diff(z, axis=3).std((2, 3)),
            np.diff(z, axis=2).std((2, 3)),
        ],
        -1,
    ).astype("f")


@torch.random.fork_rng(devices=[])
def fit_roles(patches, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    x = torch.from_numpy(features(patches))
    for _ in range(300):
        scores = net(x).squeeze(-1)
        loss = F.softplus(-scores[:, 0]).mean() + F.softplus(scores[:, 1]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def examples(train, sizes, scale):
    positive, negative, roles = [], [], []
    for im in train:
        candidates = ends.shortened_rows(ends.proposals(im), sizes, scale)
        if len(candidates):
            negative.extend(ends.endpoints(im, candidates, scale))
        pairs = ends.teachers(im, sizes)
        if pairs is None:
            continue
        roles.extend(ends.endpoints(im, pairs, scale))
        start, finish = pairs[:, 0], pairs[:, 1]
        axis = (finish - start) / np.linalg.norm(finish - start, axis=1)[:, None]
        shifted = np.stack([start + axis * scale * 1.6, finish], 1)
        positive.extend(ends.endpoints(im, shifted, scale))
    if not positive or not negative:
        return None
    return np.stack(positive), np.stack(negative), np.stack(roles)


def expected_length(rows, sizes):
    """Only one of the two expected extents may have recurrent support."""
    votes = (abs(rows[:, :1] / sizes - 1) < 0.06).sum(0)
    if (votes >= 3).sum() != 1:
        return None
    return sizes[votes.argmin()]


def extend(shape, pair, index, length, width):
    a, b = pair[index], pair[1 - index]
    u = (a - b) / np.linalg.norm(a - b)
    v = u[::-1] * [1, -1] * width / 2
    mask = np.zeros(shape, "B")
    cv.fillConvexPoly(
        mask,
        np.rint([a - v, a + v, a + u * length + v, a + u * length - v]).astype(int),
        1,
    )
    return mask > 0


@dataclass
class Roles:
    sizes: np.ndarray
    scale: float
    detector: nn.Module
    classifier: nn.Module
    limit: float

    @classmethod
    def learn(cls, train, val, sizes, seed):
        if len(sizes) != 2 or min(sizes) <= 0 or not len(val):
            return None
        sizes = np.asarray(sizes, dtype=float)
        scale = min(sizes) / 6
        data = examples(train, sizes, scale)
        if data is None:
            return None
        pos, neg, roles = data
        model = cls(sizes, scale, ends.fit(pos, neg, seed), fit_roles(roles, seed), 0.0)
        model.limit = max(
            0.0, max(model.match(im, ends.proposals(im))[0] for im in val)
        )
        return model

    def match(self, image, rows):
        candidates = ends.shortened_rows(rows, self.sizes, self.scale)
        if len(candidates) < 2:
            return -np.inf, None
        patches = ends.endpoints(image, candidates, self.scale)
        return ends.consensus(
            candidates, ends.scores(self.detector, patches), self.scale
        )

    @torch.no_grad()
    def predict(self, image, area):
        if 0 < area <= (1.6 * self.scale) ** 2:
            return None, None
        rows = ends.proposals(image)
        expected = expected_length(rows, self.sizes)
        if expected is None:
            return None, None
        score, pair = self.match(image, rows)
        if score <= self.limit or pair is None:
            return None, None
        length = expected - np.linalg.norm(pair[0] - pair[1])
        if length <= 0:
            return None, None
        patches = ends.endpoints(image, pair[None], self.scale)
        role = self.classifier(torch.from_numpy(features(patches))).flatten()
        shape = image.shape[:2]
        both = ends.outline(shape, pair, self.scale, self.scale * 2)
        if role.max() <= 0:
            return both, both
        directed = extend(shape, pair, int(role.argmin()), length, self.scale * 1.2)
        return both, directed if directed.any() else both


def inspect(root, paths, sizes, areas, seed):
    model = Roles.learn(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        sizes,
        seed,
    )
    if model is not None:
        return (
            model.predict(read(path), area)
            for path, area in zip(paths, areas, strict=True)
        )
