"""Cross-check length alarms using independent pose and learned continuation evidence."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .paired_direction import sample
from .paired_extent import lengths


def observe(image, row, length):
    angles = np.broadcast_to(np.arange(0, 360, 3), (2, 120))
    views, grid = sample(image, row[:2], length.radius, angles, compact=False)
    short, long = length.model.expected
    # Rank by the shared prefix so that background beyond the endpoint
    # cannot decide which axis is sampled.
    v = views.astype("f")
    center = v[:, :, 19:30].mean(2)
    sides = (v[:, :, 3:11].mean(2) + v[:, :, 38:46].mean(2)) / 2
    contrast = center - 0.55 * sides
    choice = contrast[:, :, 15 : short - 4].clip(0, 115).mean(2).argmax(1)
    index = np.arange(2), choice
    selected = views[index]
    observed = lengths(length.model.net, selected[None])[0]
    features = []
    for field in (center[index], contrast[index]):
        tail = field[:, short - 3 : long - 4]
        pooled = cv.blur(tail, (6, 1))
        features.extend(
            [
                field[:, 16 : short - 3].mean(1),
                tail.mean(1),
                pooled.min(1),
                pooled.max(1),
            ]
        )
    return observed, np.stack(features, 1), selected, grid[index]


def fit(observed, features, model, seed):
    # The two intact length modes provide pseudo-labels on normal images.
    distance = abs(observed[..., None] - model.expected)
    reliable = (distance.min(-1) < model.tolerance).all(1)
    labels = distance.argmin(-1)
    reliable &= model.relation.accepts(labels)
    if reliable.sum() < 16:
        return None
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor(features[reliable], dtype=torch.float32) / 100
        y = torch.tensor(labels[reliable], dtype=torch.long)
        net = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 2))
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(500):
            loss = nn.functional.cross_entropy(net(x).flatten(0, 1), y.flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@dataclass
class PairConfirmation:
    length: object
    net: nn.Module

    @classmethod
    def learn(cls, length, train, rows, seed):
        if (
            length is None
            or length.model.expected[0] <= 20
            or np.ptp(length.model.expected) < 8
        ):
            return None
        data = [
            observe(im, row, length)[:2] for im, row in zip(train, rows, strict=True)
        ]
        measured, features = map(np.stack, zip(*data, strict=True))
        net = fit(measured, features, length.model, seed)
        return cls(length, net) if net is not None else None

    @torch.no_grad()
    def inspect(self, image, row):
        observed, x, views, grid = observe(image, row, self.length)
        model = self.length.model
        p = self.net(torch.from_numpy(x) / 100).softmax(-1)
        confidence, labels = p.max(-1)
        types = labels.numpy()
        normal = bool(model.relation.accepts(types))
        strong = bool(confidence.min() > 0.99)
        valid = bool(model.accepts(observed))
        modes = abs(observed[:, None] - model.expected)
        ordinary = bool((modes.min(1) <= model.tolerance).all())
        candidate = np.zeros(image.shape[:2], bool)
        repairs = model.intervals(observed)
        if (
            repairs
            and ordinary
            and not normal
            and np.array_equal(types, modes.argmin(1))
        ):
            candidate = model.project(
                image.shape[:2], views, grid, observed, repairs, correct=True
            )
        return {
            "normal": normal,
            "strong": strong,
            "valid": valid,
            "ordinary": ordinary,
        }, candidate


def confirmed(flags):
    return flags["normal"] and (
        flags["valid"] or (flags["strong"] and flags["ordinary"])
    )


def decide(flags, marked, matched, candidate, mode="full"):
    if not marked:
        return "add" if candidate and flags["strong"] and mode != "veto" else "keep"
    if not matched or mode == "recover":
        return "keep"
    if mode == "axis":
        reject = flags["valid"]
    elif mode == "network":
        reject = flags["normal"]
    else:
        reject = confirmed(flags)
    return "remove" if reject else "keep"
