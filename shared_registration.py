"""Learn an offset score from other collections' healthy photographs."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def signals(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    low = image.min(2).astype("f")
    edge = cv.magnitude(
        cv.Sobel(gray, cv.CV_32F, 1, 0), cv.Sobel(gray, cv.CV_32F, 0, 1)
    )
    channels = np.dstack(
        (low, gray, image.max(2) - low, edge, abs(gray - cv.blur(gray, (9, 9))))
    )
    return tuple(
        np.concatenate((channels.mean(i), channels.std(i)), axis=1) for i in [0, 1]
    )


def unit(x):
    center = x - x.mean(-2, keepdims=True)
    return center / np.maximum(np.linalg.norm(center, axis=-2, keepdims=True), 1e-6)


@dataclass
class Matcher:
    windows: tuple
    radius: int

    @classmethod
    def from_profiles(cls, profiles, radius=32):
        windows = []
        for axis in zip(*profiles, strict=True):
            avg = np.mean(axis, axis=0)
            if radius < 1 or len(avg) <= 4 * radius + 1:
                raise ValueError("Not enough shared interior for this search")
            # Keep all compared windows equally far from the padded border.
            shifts = np.arange(-radius, radius + 1)
            idx = np.arange(2 * radius, len(avg) - 2 * radius)[None] - shifts[:, None]
            windows.append(unit(avg[idx]))
        return cls(tuple(windows), radius)

    def inputs(self, profiles):
        margin = self.radius * 2
        return np.stack(
            [
                (w * unit(p[margin:-margin])[None]).sum(1)
                for w, p in zip(self.windows, profiles, strict=True)
            ]
        )


@torch.random.fork_rng(devices=[])
def learn(inputs, targets, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(inputs)
    y = torch.from_numpy(targets).long()
    net = nn.Sequential(nn.Linear(x.size(-1), 16), nn.SiLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(250):
        j = torch.randint(len(y), (64,))
        loss = nn.functional.cross_entropy(net(x[j]).squeeze(-1), y[j])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def offsets(model, inputs):
    z = model(torch.from_numpy(inputs)).squeeze(-1)
    return z.argmax(-1).numpy() - inputs.shape[-2] // 2
