"""Learn expected color and its uncertainty from local grayscale texture."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from context_density import project, select


def measure(image):
    small = cv.resize(
        image, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA
    ).astype("f")
    b, g, r = cv.split(small)
    gray = (b + g + r) / 3
    planes = []
    for w in (3, 9):
        mean = cv.blur(gray, (w, w))
        std = np.sqrt((cv.blur(gray**2, (w, w)) - mean**2).clip(0))
        planes.extend([mean / 128 - 1, np.log1p(std) / 3])
    return torch.from_numpy(np.stack([*planes, b - g, r - g], -1))


def residual(net, x):
    center, raw = net(x[..., :4]).chunk(2, -1)
    scale = nn.functional.softplus(raw) + 0.4
    return (x[..., 4:] - center) / scale, scale


@torch.random.fork_rng(devices=[])
def fit(bank, seed, transform=residual, outputs=4):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(4, 32),
        nn.SiLU(),
        nn.Linear(32, 32),
        nn.SiLU(),
        nn.Linear(32, outputs),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    for _ in range(1000):
        batch = bank[torch.randint(len(bank), (1024,))]
        z, s = transform(net, batch)
        loss = (z.abs() + s.log()).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def fields(models, x):
    z = torch.stack([residual(net, x)[0] for net in models]).mean(0).numpy()
    for w in (3, 7):
        a = cv.blur(z, (w, w))
        yield np.linalg.norm(a, axis=2)


class ColorModel:
    def __init__(self, models, limits):
        self.models = models
        self.limits = limits

    @staticmethod
    def train_model(bank, seed):
        return fit(bank, seed)

    @staticmethod
    def scores(models, im):
        return fields(models, measure(im))

    @classmethod
    def learn(cls, train, valid, seeds=(42, 7)):
        bank = torch.cat([measure(im).reshape(-1, 6)[::31] for im in train])
        models = [cls.train_model(bank, seed) for seed in seeds]
        samples = [list(cls.scores(models, im)) for im in valid]
        limits = [
            (float(np.max(group)), float(np.quantile(group, 0.995)))
            for group in zip(*samples, strict=True)
        ]
        return cls(models, limits)

    def options(self, image):
        for field, (peak, level) in zip(
            self.scores(self.models, image), self.limits, strict=True
        ):
            yield project(select(field, peak, level), image.shape[:2])


class Tint(ColorModel):
    def refine(self, image, prior):
        if prior.any():
            return prior
        fine, coarse = self.options(image)
        return fine if (fine & coarse).any() else prior
