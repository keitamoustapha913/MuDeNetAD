"""Learn confidence in proposed edge movements from synthetic occlusions."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .edge_band import snap, votes
from .paste_prompt import example
from .prompt_outline import bank


def features(image, prior, proposed):
    change = prior ^ proposed
    y, x = np.where(change)
    if not len(y):
        return None
    box = np.s_[
        max(0, y.min() - 20) : y.max() + 21, max(0, x.min() - 20) : x.max() + 21
    ]
    tile = image[box]
    index = change[box]
    gray = cv.cvtColor(tile, cv.COLOR_BGR2GRAY).astype("f")
    grad = cv.magnitude(cv.Sobel(gray, -1, 1, 0), cv.Sobel(gray, -1, 0, 1))
    planes = [gray / 128 - 1, np.log1p(grad) / 5]
    for mask in (prior[box], proposed[box]):
        planes.append(np.float32(mask))
        for w in (2, 4, 7):
            planes.extend(
                [votes(tile, mask, w), cv.blur(np.float32(mask), (2 * w + 1,) * 2)]
            )
    return np.stack([a[index] for a in planes], 1)


def learn(train, seed, count=1600):
    tiles = bank(train)
    if not tiles or min(train.shape[1:3]) < 128:
        return None
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for _ in range(count):
        x, y = example(
            train[rng.integers(len(train))], tiles[rng.integers(len(tiles))], rng
        )
        prior = x[..., 3] > 0
        proposed = snap(x[..., :3], prior, int(rng.choice([2, 4, 7])))
        z = features(x[..., :3], prior, proposed)
        if z is not None:
            xs.append(z)
            ys.append(y[prior ^ proposed])
    if not xs:
        return None
    x = torch.from_numpy(np.concatenate(xs))
    y = torch.from_numpy(np.concatenate(ys))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[1], 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(1200):
            j = torch.randint(len(y), (512,))
            loss = nn.functional.binary_cross_entropy_with_logits(net(x[j])[:, 0], y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def proposals(net, image, prior, width):
    proposed = snap(image, prior, width)
    z = features(image, prior, proposed)
    if z is None:
        return {}
    index = prior ^ proposed
    p = net(torch.from_numpy(z))[:, 0].sigmoid().numpy()
    result = {}
    for level in (0.5, 0.75, 0.9, 0.95):
        mask = prior.copy()
        mask[index] = np.where(prior[index], p >= 1 - level, p > level)
        result[str(level)] = mask
    return result


def correct(net, image, prior):
    if net is None or not prior.any():
        return prior
    return proposals(net, image, prior, 2).get("0.95", prior)


class EdgeInspector:
    def __init__(self, prior, inventory=None, net=None):
        self.prior = prior
        self.route = prior.route
        self.inventory = inventory
        self.net = net

    @classmethod
    def learn(cls, train, val, seed):
        from .spatial_tip import find_stage
        from .strip_practice import StripInspector
        from .trim_inspector import TrimInspector

        prior = StripInspector.learn(train, val, seed)
        if prior.route != "mobile":
            return cls(prior)
        stage = find_stage(prior, TrimInspector)
        if stage is None or stage.inventory is None:
            return cls(prior)
        return cls(prior, stage.inventory, learn(train, seed))

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.net is None or not prior.any() or self.inventory.predict(image).any():
            return prior
        return correct(self.net, image, prior)
