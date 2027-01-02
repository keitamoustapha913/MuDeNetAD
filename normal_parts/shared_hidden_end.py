"""Predict a hidden member of a repeated pair from the remaining colored pixels."""

import numpy as np
import torch
from torch import nn

from .shared_thick_parts import parts


def frame(train, cut, k):
    differences = []
    for x in train:
        _, _, centers, _ = parts(x, cut, k)
        differences.append(centers[1] - centers[0])
    d = np.stack(differences)
    axis = np.linalg.eigh(d.T @ d)[1][:, -1]
    return np.stack((axis, [-axis[1], axis[0]]), axis=1)


def box(points):
    lo, hi = np.percentile(points, [0.5, 99.5], axis=0)
    return np.r_[(lo + hi) / 2, hi - lo + 1]


def examples(x, cut, k, axes):
    labels, ids, centers, _ = parts(x, cut, k)
    if len(ids) not in (1, 2):
        return
    xy = np.argwhere(x > cut * 0.65)[:, ::-1]
    for j, (idx, center) in enumerate(zip(ids, centers, strict=True)):
        if len(ids) == 2:
            direction = np.sign((centers[1 - j] - center) @ axes[:, 0])
        else:
            projected = (xy - center) @ axes[:, 0]
            direction = (
                1 if np.percentile(projected, 99) > -np.percentile(projected, 1) else -1
            )
        basis = axes * direction
        points = (xy - center) @ basis
        visible = box((np.argwhere(labels == idx)[:, ::-1] - center) @ basis)
        target = None
        if len(ids) == 2:
            hidden = (np.argwhere(labels == ids[1 - j])[:, ::-1] - center) @ basis
            target = box(hidden)
            points = points[points[:, 0] < hidden[:, 0].min()]
        tail = points[points[:, 0] > visible[0] + visible[2] / 2]
        if len(tail) < 10:
            continue
        length = np.percentile(tail[:, 0], 99)
        samples = []
        for lower, upper in ((0.25, 0.45), (0.45, 0.65), (0.65, 0.85)):
            segment = tail[
                (tail[:, 0] > lower * length) & (tail[:, 0] <= upper * length), 1
            ]
            samples.append(np.median(segment) if len(segment) else 0.0)
        yield np.r_[length, samples, visible[2:]], target, center, basis


@torch.random.fork_rng(devices=[])
def fit(features, targets, seed):
    torch.manual_seed(seed)
    x = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(targets, dtype=torch.float32)
    mean = x.mean(0)
    scale = x.std(0).clamp_min(1)
    z = (x - mean) / scale
    center = y.mean(0)
    spread = y.std(0).clamp_min(1)
    net = nn.Sequential(nn.Linear(z.shape[1], 32), nn.SiLU(), nn.Linear(32, 4))
    opt = torch.optim.AdamW(net.parameters(), lr=0.015)
    for _ in range(400):
        loss = (net(z) - (y - center) / spread).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(a):
        normalized = (torch.tensor(a, dtype=x.dtype) - mean) / scale
        return (net(normalized) * spread + center).numpy()

    return predict


def draw(shape, center, basis, estimate):
    xy = np.indices(shape)[::-1].transpose(1, 2, 0)
    return np.all(
        np.abs((xy - center) @ basis - estimate[:2]) <= estimate[2:] / 2, axis=-1
    )


def exposed(features, targets):
    """Simulate extra visible material when an end no longer covers the link."""
    copies = np.tile(features, (5, 1))
    copies[:, 0] += np.repeat(np.linspace(0, 1, 5), len(features)) * np.tile(
        targets[:, 2], 5
    )
    return copies, np.tile(targets, (5, 1))


class Completion:
    def __init__(self, train, cut, k, seed):
        self.axes = frame(train, cut, k)
        self.cut = cut
        self.k = k
        pairs = [row for x in train for row in examples(x, cut, k, self.axes)]
        a = np.stack([r[0] for r in pairs])
        b = np.stack([r[1] for r in pairs])
        linear = np.linalg.lstsq(np.c_[a, np.ones(len(a))], b, rcond=None)[0]
        augmented, labels = exposed(a, b)
        self.methods = {
            "average": lambda f: b.mean(0),
            "linear": lambda f: np.r_[f, 1] @ linear,
            "shuffled_end": fit(a, np.random.default_rng(seed).permutation(b), seed),
            "neural_end": fit(a, b, seed),
            "exposed": fit(augmented, labels, seed),
            "exposed_shuffled": fit(
                augmented, np.random.default_rng(seed).permutation(labels), seed
            ),
        }
        self.minimum = a[:, 0].min() * 0.8

    def validation(self, valid):
        pairs = [row for x in valid for row in examples(x, self.cut, self.k, self.axes)]
        for name, predict in self.methods.items():
            error = np.stack([predict(f) - target for f, target, _, _ in pairs])
            yield (
                name,
                len(pairs),
                np.linalg.norm(error[:, :2], axis=1).mean(),
                np.abs(error[:, 2:]).mean(),
            )

    def extend(self, x, count, prior):
        outputs = dict.fromkeys(self.methods, prior)
        if count != 1:
            return outputs
        row = next(examples(x, self.cut, self.k, self.axes), None)
        if row is not None:
            f, _, center, basis = row
            if f[0] >= self.minimum:
                for name, predict in self.methods.items():
                    outputs[name] = draw(x.shape, center, basis, predict(f))
        return outputs
