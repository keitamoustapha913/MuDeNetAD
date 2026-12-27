"""Predict the opposite support's extent relative to its attachment."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .bridge import box_at, ends, measure
from .site_socket import learn, proposal


def describe(b, boxes, points):
    features, labels, sizes = [], [], []
    for side, (_, y, _, height) in enumerate(boxes):
        offset = points[side] - y
        group = np.argmin(abs(b.heights - height))
        index = np.argmin(abs(b.pairs[group][:, side] - offset / height))
        labels.append(sum(map(len, b.pairs[:group])) + index)
        sizes.append(group)
        features.append([offset / b.pitch, (height - offset) / b.pitch])
    return np.array(features, dtype="f"), np.array(labels), sizes


def sample(b, image):
    im = b.orient(image)
    boxes = ends(im, b.cut)
    if len(boxes) != 2:
        return None
    item = measure(im, boxes, b.cut)
    if item is None:
        return None
    mask, points, _ = item
    if points is None:
        return None
    return describe(b, boxes, points), boxes, mask


def fit(rows, classes, seed):
    x = torch.from_numpy(np.stack([v[0] for v in rows]))
    y = torch.from_numpy(np.stack([v[1] for v in rows])).flip(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, classes))
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        for _ in range(350):
            loss = nn.functional.cross_entropy(net(x.flatten(0, 1)), y.flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def intervals(b):
    return np.vstack(
        [
            np.stack([-pairs, 1 - pairs], -1) * height
            for pairs, height in zip(b.pairs, b.heights, strict=True)
        ]
    )


def outline(b, shape, boxes, mask, actual, expected):
    ext = intervals(b)
    out = np.zeros(shape, "uint8")
    left, right = boxes[0][0] + boxes[0][2], boxes[1][0]
    for j, edge in enumerate((left, right)):
        cx = edge + (1 if j else -1) * b.depth / 2
        anchor = boxes[j][1] - ext[actual[j], j, 0]
        for a, h in zip(ext[actual[j], j], ext[expected[j], j], strict=True):
            if abs(a - h) > b.pitch / 2:
                box_at(out, cx, anchor + (a + h) / 2, b.depth, abs(a - h) + b.width / 2)
    # Polygon edges are inclusive. Keep both support rectangles out of the span.
    out[:, left:right] = mask
    return b.orient(out > 0)


@dataclass
class Flank:
    support: tuple
    net: nn.Module
    reference: np.ndarray
    targets: np.ndarray

    @classmethod
    def learn(cls, train, val, seed):
        support = learn(train, val, seed)
        if support is None:
            return None
        b = support[0]
        rows = [item[0] for im in train if (item := sample(b, im)) is not None]
        if not rows:
            return None
        net = fit(rows, sum(map(len, b.pairs)), seed)
        return cls(
            support,
            net,
            np.concatenate([r[0] for r in rows]),
            np.concatenate([r[1][::-1] for r in rows]),
        )

    @torch.no_grad()
    def predict(self, x):
        distances = ((x[:, None] - self.reference) ** 2).sum(-1)
        return {
            "neural": self.net(torch.from_numpy(x)).argmax(-1).flip(0).numpy(),
            "nearest": self.targets[distances.argmin(1)][::-1],
        }

    def options(self, image):
        kind, _, verified = proposal(self.support, image)
        if kind != "type" or not verified:
            return {}
        b = self.support[0]
        item = sample(b, image)
        if item is None:
            return {}
        (x, labels, sizes), boxes, mask = item
        if sizes[0] == sizes[1]:
            return {}
        return {
            key: outline(b, b.orient(image).shape[:2], boxes, mask, labels, other)
            for key, other in self.predict(x).items()
        }

    def refine(self, image, prior):
        return self.options(image).get("neural", prior) if prior.any() else prior
