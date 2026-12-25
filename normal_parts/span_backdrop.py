"""Predict the hidden background from material-free neighborhoods on normal photos."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def crop(image, centers, normal, width):
    axis = np.array([normal[1], -normal[0]])
    v, u = np.mgrid[-10:11, -10:11] * (width / 5)
    grid = centers[:, None, None, :] + u[..., None] * axis + v[..., None] * normal
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    return np.concatenate(
        [
            cv.remap(
                gray, np.float32(batch.reshape(-1, 21, 2)), None, cv.INTER_LINEAR
            ).reshape(-1, 21, 21)
            for batch in np.array_split(grid, 1 + len(grid) // 1024)
        ]
    )


def examples(gap, images, rows, seed, *, background=True):
    rng = np.random.default_rng(seed)
    out = []
    for im, row in zip(images, rows, strict=True):
        frame, mask = gap.sample(im, row)
        if background:
            valid = cv.dilate(np.uint8(mask), np.ones((23, 17), np.uint8)) == 0
        else:
            valid = cv.erode(np.uint8(mask), np.ones((3, 3), np.uint8)) > 0
        valid[:22] = valid[-22:] = False
        y, x = np.where(valid[:, gap.section])
        if not len(x):
            continue
        ids = rng.integers(len(x), size=64)
        points = (
            frame.origin
            + (x[ids, None] + gap.section.start) * frame.axis / 160
            + (y[ids, None] - frame.half) * frame.normal
        )
        out.append(crop(im, points, frame.normal, gap.width))
    return np.concatenate(out) if out else np.empty((0, 21, 21), np.uint8)


def sides(z):
    return torch.cat([z[:, :7], z[:, -7:]], dim=1).flatten(1)


@dataclass
class Backdrop:
    net: nn.Module
    width: float
    references: np.ndarray | None = None

    @classmethod
    def learn(cls, gap, images, rows, seed, val):
        data = examples(gap, images, rows["train"], seed)
        controls = [
            examples(gap, val, rows["val"], seed + 1, background=b)
            for b in (True, False)
        ]
        if not len(data) or not all(len(c) for c in controls):
            return None
        z = torch.tensor(data).float() / 127.5 - 1
        context = sides(z)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(context.shape[1], 128),
                nn.SiLU(),
                nn.Linear(128, 64),
                nn.SiLU(),
                nn.Linear(64, 9),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.004)
            for _ in range(650):
                i = torch.randint(len(z), (256,))
                target = z[i, 9:12, 9:12].flatten(1)
                loss = (net(context[i]) - target).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        model = cls(net.eval(), gap.width)
        model.references = np.stack(
            [np.median(model.residuals(c), axis=0) for c in controls]
        )
        return model

    @torch.no_grad()
    def residuals(self, patches):
        z = torch.tensor(patches).float() / 127.5 - 1
        context = sides(z)
        target = z[:, 9:12, 9:12].flatten(1)
        return torch.stack(
            [
                (guess - target).abs().mean(1)
                for guess in (self.net(context), context.mean(1, keepdim=True))
            ],
            1,
        ).numpy()

    def measure(self, image, mask, frame):
        points = np.column_stack(np.where(mask)[::-1])
        patches = crop(image, points, frame.normal, self.width)
        return np.median(self.residuals(patches), axis=0)

    def exposed(self, errors):
        return (errors <= self.references.mean(0)) | (
            self.references[0] >= self.references[1]
        )
