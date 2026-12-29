"""Find persistent colored areas and measure multiscale deviations within them."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def fields(image):
    b, g, r = cv.split(image.astype("f"))
    diff = cv.merge((b - r, g - b, r - g))
    return np.dstack([cv.blur(diff, (k, k))[2::4, 2::4] for k in (9, 17, 33)])


def stable(mean, scale):
    h, w = mean.shape[:2]
    strength = (abs(mean) / (scale + 2)).reshape(h, w, 3, 3).max(3).mean(2)
    _, mask = cv.threshold(
        np.clip(strength * 10, 0, 255).astype("B"), 0, 1, cv.THRESH_OTSU
    )
    core = cv.erode(mask, np.ones((7, 7), "B"), borderValue=0)
    _, labels, stats, _ = cv.connectedComponentsWithStats(core)
    keep = stats[:, 4] >= 49
    keep[0] = False
    return keep[labels]


def features(image, mean, scale):
    z = abs((fields(image) - mean) / scale).reshape(*mean.shape[:2], 3, 3)
    return z.max(3), cv.blur(z.mean(2).max(2), (7, 7))


def segment(response, core, limit, learned=None):
    if not core.any():
        return np.zeros_like(core)
    peak = np.where(core, response, -np.inf).argmax()
    if response.flat[peak] <= limit:
        return np.zeros_like(core)
    if learned is None:
        candidates = response > (response.flat[peak] + np.median(response[core])) * 0.5
    else:
        candidates = learned > 0
    _, labels = cv.connectedComponents(candidates.astype("B"))
    label = labels.flat[peak]
    return (labels == label) & (label != 0)


@torch.random.fork_rng(devices=[])
def fit_boundary(train, mean, scale, core, seed):
    rng = np.random.default_rng(seed)
    sites = np.argwhere(core)
    data = []
    for _ in range(512):
        y, x = sites[rng.integers(len(sites))]
        y = int(np.clip(y, 12, len(mean) - 12))
        x = int(np.clip(x, 12, mean.shape[1] - 12))
        area = np.s_[y - 12 : y + 12, x - 12 : x + 12]
        crop = train[rng.integers(len(train))][
            4 * (y - 12) : 4 * (y + 12), 4 * (x - 12) : 4 * (x + 12)
        ].astype("f")
        mask = np.zeros(crop.shape[:2], "B")
        if rng.random() < 0.8:
            cv.ellipse(
                mask,
                tuple(map(int, rng.integers(38, 59, 2))),
                tuple(map(int, rng.integers(6, 34, 2))),
                int(rng.integers(180)),
                0,
                360,
                1,
                -1,
            )
            alpha = cv.GaussianBlur(mask.astype("f"), (5, 5), 1)
            crop = np.clip(crop + alpha[..., None] * rng.uniform(-65, 65, 3), 0, 255)
        values, _ = features(crop, mean[area], scale[area])
        data.append(np.dstack([values, mask[2::4, 2::4]]))
    torch.manual_seed(seed)
    tensors = torch.from_numpy(np.stack(data)).permute(0, 3, 1, 2)
    net = nn.Sequential(
        nn.Conv2d(3, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(300):
        batch = tensors[torch.randint(len(tensors), (16,))]
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(batch[:, :3]), batch[:, 3:]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def strongest_component(logits, core):
    """Sum positive neural evidence within each connected part of the stable area."""
    _, labels = cv.connectedComponents(((logits > 0) & core).astype("B"))
    totals = np.bincount(labels.ravel(), weights=logits.ravel())
    totals[0] = 0
    chosen = totals.argmax()
    return float(totals[chosen]), (labels == chosen) & (chosen != 0)


@torch.no_grad()
def neural_field(x, net):
    return net(torch.from_numpy(x).permute(2, 0, 1)[None])[0, 0].numpy()


@dataclass
class ChromaField:
    mean: np.ndarray
    scale: np.ndarray
    core: np.ndarray
    limit: float
    net: nn.Module | None = None
    neural_limit: float | None = None

    @classmethod
    def learn(cls, train, validation, seed, learned=True):
        if len(train) < 2 or not len(validation):
            return None
        values = np.stack([fields(im) for im in train])
        mean = values.mean(0)
        scale = values.std(0) + 1
        core = stable(mean, scale)
        if not core.any() or min(core.shape) < 24:
            return None
        limit = 0.0
        for f in values:
            z = abs((f - mean) / scale).reshape(*core.shape, 3, 3)
            limit = max(limit, float(cv.blur(z.mean(2).max(2), (7, 7))[core].max()))
        for image in validation:
            limit = max(limit, float(features(image, mean, scale)[1][core].max()))
        net = fit_boundary(train, mean, scale, core, seed) if learned else None
        return cls(mean, scale, core, limit, net)

    def calibrate_neural(self, train, validation):
        if self.net is None or not len(train) or not len(validation):
            raise ValueError(
                "Neural calibration needs a network and both normal splits"
            )
        limit = 0.0
        for split in (train, validation):
            for image in split:
                x, _ = features(image, self.mean, self.scale)
                strength, _ = strongest_component(neural_field(x, self.net), self.core)
                limit = max(limit, strength)
        self.neural_limit = limit

    @torch.no_grad()
    def predict(self, image, prior):
        if prior.any():
            return prior
        x, response = features(image, self.mean, self.scale)
        if self.neural_limit is not None:
            strength, selected = strongest_component(
                neural_field(x, self.net), self.core
            )
            if strength <= self.neural_limit:
                return prior
        else:
            if response[self.core].max() <= self.limit:
                return prior
            learned = None if self.net is None else neural_field(x, self.net)
            selected = segment(response, self.core, self.limit, learned)
        return (
            cv.resize(
                selected.astype("B"), prior.shape[::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
        )
