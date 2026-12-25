"""Learn recurring appearances inside a region and check for substitutions."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.cluster.vq import kmeans2
from torch import nn
from torch.nn import functional as F


def colors(image):
    raw = cv.blur(image, (5, 5))[::4, ::4].astype("f")
    return np.concatenate([raw, raw / raw.sum(2, keepdims=True).clip(1)], 2)


def coherence(mask, probabilities, widths=(5, 9, 13)):
    """Chance that two nearby pixels share a given class, averaged over scales."""
    field = np.zeros((*mask.shape, probabilities.shape[1]), "f")
    field[mask] = probabilities
    return np.mean(
        [(cv.blur(field, (w, w))[mask] ** 2).mean(0) for w in widths], axis=0
    )


@dataclass
class Balance:
    floor: np.ndarray
    ceiling: np.ndarray

    @classmethod
    def calibrate(cls, observations):
        # Share the worst relative deficit across types in the same region.
        med = np.median(observations, axis=0)
        ratio = (observations / med.clip(1e-12)).min()
        return cls(med * ratio, observations.max(0))

    def substitution(self, row):
        return bool((row < self.floor).any() and (row > self.ceiling).any())


@dataclass
class Mixture:
    mask: np.ndarray
    mean: torch.Tensor
    scale: torch.Tensor
    net: nn.Module
    balance: Balance | None = None

    @classmethod
    def learn(cls, train, validation, mask, seed, *, steps=500):
        """Learn four soft appearance classes from provisional patch labels."""
        if not len(train) or not len(validation) or not mask.any():
            return None
        data = torch.tensor(np.concatenate([colors(im)[mask] for im in train]))
        sample = data[::13]
        if len(sample) < 4 or len(torch.unique(sample[:512], dim=0)) < 4:
            return None
        mean = data.mean(0)
        scale = data.std(0).clamp_min(0.0001)
        values = (data - mean) / scale
        init, labels = kmeans2(values.numpy()[::13], 4, minit="++", seed=seed, iter=20)
        if len(np.unique(labels)) < 4:
            return None
        centers = torch.tensor(init)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 4))
            opt = torch.optim.AdamW(net.parameters(), lr=0.01)
            for _ in range(steps):
                z = values[torch.randint(len(values), (1024,))]
                target = torch.cdist(z, centers).argmin(1)
                loss = F.cross_entropy(net(z), target)
                opt.zero_grad()
                loss.backward()
                opt.step()
        model = cls(mask, mean, scale, net.eval())
        rows = [model.measure(im) for group in (train, validation) for im in group]
        model.balance = Balance.calibrate(np.stack(rows))
        return model

    @torch.no_grad()
    def measure(self, image):
        x = torch.from_numpy(colors(image)[self.mask])
        p = self.net((x - self.mean) / self.scale).softmax(-1).numpy()
        return coherence(self.mask, p)

    def predict(self, image):
        if self.balance.substitution(self.measure(image)):
            return cv.resize(self.mask.astype("f"), image.shape[1::-1])
        return None

    def report(self):
        return {
            "area": int(self.mask.sum()),
            "floor": self.balance.floor.tolist(),
            "ceiling": self.balance.ceiling.tolist(),
        }
