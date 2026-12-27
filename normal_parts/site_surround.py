"""Predict the appearance and uncertainty of a center from its neighbors."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_bruise import crops
from .site_crowd import locate
from .site_manifold import DISTANCE, project


def ring_features(c):
    z = cv.cvtColor(c, cv.COLOR_BGR2YCrCb).astype("f")
    a = []
    for d in (3, 7, 13):
        f = cv.blur(z, (d, d))
        padded = cv.copyMakeBorder(f, d, d, d, d, cv.BORDER_REFLECT_101)
        for i, j in [
            (0, 0),
            (-1, 0),
            (1, 0),
            (0, 1),
            (0, -1),
            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 1),
        ]:
            a.append(
                padded[d - i * d : d - i * d + 96, d - j * d : d - j * d + 96][
                    1::3, 1::3
                ]
            )
    return np.stack(a, 2).reshape(32, 32, 3, 9, 3)


def neighborhoods(cubes):
    return np.stack([ring_features(c) for c in cubes.reshape(-1, 96, 96, 3)])


def split_context(a):
    """Separate the eight neighbor summaries from the center residual at each scale."""
    center = a[..., 0, :]
    edge = a[..., 1:, :]
    avg = edge.mean(-2)
    return np.concatenate(
        [
            ((edge - avg[..., None, :]) / 30).reshape(len(a), -1),
            ((avg - 128) / 65).reshape(len(a), -1),
        ],
        1,
    ), ((center - avg) / 15).reshape(len(a), -1)


def fit_network(a, seed):
    with torch.random.fork_rng(devices=[]):
        return train_network(a, seed)


def train_network(a, seed):
    torch.manual_seed(seed)
    x, y = map(
        torch.from_numpy, split_context(a[:, DISTANCE < 13].reshape(-1, 3, 9, 3))
    )
    net = nn.Sequential(
        nn.Linear(81, 80), nn.SiLU(), nn.Linear(80, 48), nn.SiLU(), nn.Linear(48, 18)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(1600):
        j = torch.randint(len(x), (512,))
        # Gaussian negative log likelihood with a learned log variance per target.
        mu, s = net(x[j]).chunk(2, 1)
        s = s.clamp(-6, 3)
        loss = ((mu - y[j]).square() * (-s).exp() + s).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def errors(net, a):
    out = []
    for row in np.array_split(a, len(a) // 12 + 1):
        x, y = map(torch.from_numpy, split_context(row.reshape(-1, 3, 9, 3)))
        mu, s = net(x).chunk(2, 1)
        err = (mu - y).square() * (-s.clamp(-6, 3)).exp()
        out.append(err.numpy().reshape(len(row), 32, 32, 3, 3))
    return np.concatenate(out)


def scores(nets, a):
    if not nets:
        _, y = split_context(a.reshape(-1, 3, 9, 3))
        return np.log1p(y**2).sum(1).reshape(a.shape[:3])
    return np.mean([np.log1p(errors(net, a)).sum((3, 4)) for net in nets], axis=0)


def strongest(field, width):
    local = cv.blur(field, (width, width))
    y, x = np.unravel_index(
        np.where(DISTANCE < 11, local, -1).argmax(),
        field.shape,
    )
    return local[y, x], y, x


def limits(fields):
    return {w: max(strongest(f, w)[0] for f in fields) for w in (3, 5, 7)}


def proposal(fields, points, radius, shape, thresholds, floor):
    mask = np.zeros(shape, bool)
    for f, p in zip(fields, points[:-1], strict=True):
        if p[2] < floor:
            continue
        for w, t in thresholds.items():
            anchor = strongest(f, w)
            if anchor[0] > t:
                mask |= project(f, p, radius, shape, anchor, 0.65)
    return mask


def patches(ims, model):
    points = locate(model.detector, ims)
    return points, neighborhoods(
        np.stack(
            [crops(im, p, model.radius) for im, p in zip(ims, points, strict=True)]
        )
    )


@dataclass
class Surround:
    model: object
    predictors: dict
    floor: float

    @classmethod
    def fit(cls, model, train, val, *, starts=((42, 7), (13, 31))):
        _, a = patches(train[::2], model)
        points, b = patches(val, model)
        predictors = {}
        for tag, seeds in zip(
            ("average", "primary", "repeat"), ((), *starts), strict=True
        ):
            nets = [fit_network(a, s) for s in seeds]
            predictors[tag] = (nets, limits(scores(nets, b)))
        return cls(model, predictors, float(np.percentile(points[:, :-1, 2], 25)))

    def options(self, im):
        points, a = patches([im], self.model)
        out = {}
        for tag, (nets, t) in self.predictors.items():
            fields = scores(nets, a)
            for label, floor in [(tag, self.floor), (tag + "_open", -np.inf)]:
                mask = proposal(
                    fields, points[0], self.model.radius, im.shape[:2], t, floor
                )
                if mask.any():
                    out[label] = mask
        return out
