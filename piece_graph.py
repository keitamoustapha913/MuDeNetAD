"""Score individual regions by compatibility with position and adjacent regions."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def components(labels):
    out = np.zeros_like(labels, dtype=np.int32)
    offset = 0
    for group in np.unique(labels):
        mask = labels == group
        n, index = cv.connectedComponents(mask.astype("uint8"), connectivity=4)
        out[mask] = offset + index[mask] - 1
        offset += n - 1
    return out


def edges(ids):
    a = np.r_[ids[1:].ravel(), ids[:, 1:].ravel()]
    b = np.r_[ids[:-1].ravel(), ids[:, :-1].ravel()]
    keep = a != b
    return np.r_[a[keep], b[keep]], np.r_[b[keep], a[keep]]


def aggregate(index, values, n):
    return np.stack(
        [np.bincount(index, weights=v, minlength=n) for v in values.T], 1
    ).astype("f")


def describe(data, labels):
    ids = components(labels)
    h, w = labels.shape
    x = data.reshape(h * w, -1)
    flat = ids.ravel()
    area = np.bincount(flat).astype("f")[:, None]
    n = len(area)

    def average(values):
        return aggregate(flat, values, n) / area

    y, z = np.mgrid[:h, :w].astype("f")
    position = np.stack([z.ravel() / w, y.ravel() / h], 1)
    mean = average(x)
    center = average(position)
    spread = np.sqrt((average(position**2) - center**2).clip(0))
    dev = np.sqrt((average(x * x) - mean**2).clip(0))
    types = average(np.eye(8, dtype="f")[labels.ravel()])
    source, target = edges(ids)
    perimeter = np.bincount(source, minlength=n).astype("f")[:, None]
    adjacent = aggregate(source, np.c_[mean, types][target], n) / perimeter.clip(1)
    geometry = np.c_[center, spread, np.log(area), np.log1p(perimeter)]
    return ids, np.c_[geometry, adjacent, mean, dev, types].astype("f")


def grouped_ranks(data):
    """Contiguous ranks by class and area, plus the interval for each rank."""
    label = data[:, -8:].argmax(1)
    order = data[:, 4].argsort()
    order = order[label[order].argsort(stable=True)]
    count = torch.bincount(label, minlength=8)
    start = count.cumsum(0) - count
    return order, start[label[order]], count[label[order]]


def within(i, j, start, size, near):
    """Use a uniform donor or one near the same area rank inside each class."""
    lower = start[i]
    n = size[i]
    result = lower + (j * n).long()
    radius = (n // 20).clamp_min(1)
    local = i + near
    return torch.where(near.abs() <= radius, local.clamp(lower, lower + n - 1), result)


class Compatibility(nn.Module):
    def __init__(self, width, context):
        super().__init__()
        self.context = context
        self.net = nn.Sequential(
            nn.Linear(width, 96),
            nn.SiLU(),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )

    def forward(self, x):
        if not self.context:
            x = torch.cat([x[:, :6], torch.zeros_like(x[:, 6:22]), x[:, 22:]], 1)
        return self.net(x).flatten()

    @classmethod
    def fit(cls, rows, seed, context, steps=700, same_type=False):
        data = torch.as_tensor(np.concatenate(rows), dtype=torch.float32)
        mean = data.mean(0)
        std = data.std(0, unbiased=False).clamp_min(0.005)
        x = (data - mean) / std
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls(x.shape[1], context)
            net.register_buffer("mean", mean)
            net.register_buffer("std", std)
            opt = torch.optim.AdamW(net.parameters(), lr=0.003)
            # Sample donors near the query's area rank as well as unconstrained donors.
            order = data[:, 4].argsort()
            if same_type:
                order, start, size = grouped_ranks(data)
            for _ in range(steps):
                i = torch.randint(len(x), (512,))
                j = torch.randint(len(x), (512,))
                radius = max(1, len(x) // 20)
                j[::2] = (i[::2] + torch.randint(-radius, radius + 1, (256,))).clamp(
                    0, len(x) - 1
                )
                if same_type:
                    radius = (size[i] // 20).clamp_min(1)
                    near = (torch.rand(len(i)) * (2 * radius + 1)).long() - radius
                    near[1::2] = radius[1::2] + 1
                    j = within(i, torch.rand(len(i)), start, size, near)
                real = x[order[i]]
                fake = torch.cat([real[:, :22], x[order[j], 22:]], 1)
                loss = F.softplus(net(real)).mean() + F.softplus(-net(fake)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return net.eval()

    @torch.no_grad()
    def score(self, rows):
        return self((torch.as_tensor(rows) - self.mean) / self.std).numpy()


def masks(ids, rows, scores, cutoff):
    active = scores > cutoff
    labels = rows[:, -8:].argmax(1)
    shared = np.isin(labels, labels[active])
    return active[ids], shared[ids]


class PieceInspector:
    """Fit on two normal collections and score one image at a time."""

    def __init__(self, train, valid, seed=42, context=True, same_type=False):
        from dense_compatibility import cells
        from moving_groups import Appearance

        features = np.stack([cells(im) for im in train])
        self.encoder = Appearance.fit(features, seed)
        groups = self.encoder.assign(features).argmax(-1)
        rows = [
            describe(x, label)[1] for x, label in zip(features, groups, strict=True)
        ]
        self.model = Compatibility.fit(rows, seed, context, same_type=same_type)
        validation = np.concatenate([self.graph(im)[1] for im in valid])
        self.limit = float(self.model.score(validation).max())

    def graph(self, image):
        from dense_compatibility import cells

        data = cells(image)
        return describe(data, self.encoder.assign(data).argmax(-1))

    def predict(self, image):
        from profile_vote import resize

        ids, rows = self.graph(image)
        selected, _ = masks(ids, rows, self.model.score(rows), self.limit)
        return resize(selected, image.shape[:2])
