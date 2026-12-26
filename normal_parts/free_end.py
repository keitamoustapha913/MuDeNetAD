"""Learn which end of a detected extension normally meets a landmark."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def views(image, ends, radius):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    y, x = np.mgrid[-24:24, -32:48]
    patches = []
    for a, b in (ends, ends[::-1]):
        d = (b - a) / np.linalg.norm(b - a)
        grid = a + (x[..., None] * d + y[..., None] * d[::-1] * [-1, 1]) * radius / 20
        patches.append(cv.remap(gray, grid.astype("f"), None, cv.INTER_LINEAR))
    return np.stack(patches)


def pairs(images, rows, body):
    for image, row in zip(images, rows, strict=True):
        radius = body.body.radius
        for j, anchor in enumerate(row[:-1, :2]):
            area, ends = body.measure(image, np.delete(row[:-1, :2], j, axis=0))
            if area <= body.low or ends is None:
                continue
            near, far = np.argsort(np.linalg.norm(ends - anchor, axis=1))
            if (
                np.linalg.norm(ends[near] - anchor) > 2 * radius
                or np.linalg.norm(ends[far] - anchor) < 3 * radius
            ):
                continue
            yield views(image, ends[[near, far]], radius)


def train_net(patches, seed):
    # The first patch faces away from the hidden landmark. Randomly conceal
    # both outer surfaces so the net can also learn cues inside the shaft.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.from_numpy(patches).float() / 128 - 1
        net = nn.Sequential(
            nn.Conv2d(1, 12, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(12, 16, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(16 * 6 * 10, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        for step in range(400):
            samples = x[torch.randint(len(x), (24,))].clone()
            shift = torch.randint(-5, 6, (24, 1, 1, 1))
            edge = torch.randint(23, 39, (24, 1, 1, 1))
            samples = torch.where(
                torch.arange(80) < edge, torch.rand(24, 1, 1, 1) * 0.45 - 0.95, samples
            )
            index = (torch.arange(80) + shift).clamp(0, 79)
            samples = samples.gather(3, index.expand_as(samples))
            logits = net(samples.flatten(0, 1)[:, None]).view(-1, 2)
            loss = nn.functional.softplus(logits[:, 1] - logits[:, 0]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@dataclass
class FreeEnd:
    net: object
    radius: float
    template: np.ndarray

    @classmethod
    def learn(cls, train, rows, body, seed):
        data = np.asarray(list(pairs(train, rows, body)))
        if len(data) < 16:
            raise ValueError("Too few isolated extensions")
        median = np.median(data.astype("f"), axis=0)
        return cls(train_net(data, seed), body.body.radius, median)

    @torch.no_grad()
    def scores(self, patches):
        values = torch.from_numpy(patches).float() / 128 - 1
        direct = self.net(values[:, None]).flatten().numpy()
        values[:, :, :32] = -0.75
        hidden = self.net(values[:, None]).flatten().numpy()
        delta = patches.astype("f") - self.template[1]
        return {
            "visible": direct,
            "hidden": hidden,
            "distance": np.abs(delta).mean((1, 2)),
            "inside": np.abs(delta[:, :, 28:]).mean((1, 2)),
        }

    def masks(self, image, ends):
        out = {}
        patches = views(image, ends, self.radius)
        for name, score in self.scores(patches).items():
            j = int(score.argmax())
            a, b = ends[j], ends[1 - j]
            d = (a - b) / np.linalg.norm(a - b)
            for offset in (0.5, 0.75, 1.0):
                mask = np.zeros(image.shape[:2], np.uint8)
                center = tuple(np.rint(a + d * self.radius * offset).astype(int))
                cv.circle(mask, center, round(self.radius), 1, -1)
                out[f"{name}_{offset}"] = mask > 0
        return out
