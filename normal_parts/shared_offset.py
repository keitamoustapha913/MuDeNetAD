"""Estimate a landmark correction from matches to a product's normal patches."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

GRID = (
    torch.stack(
        torch.meshgrid(torch.arange(-4, 5), torch.arange(-4, 5), indexing="xy"), -1
    )
    .float()
    .reshape(-1, 2)
)


def crop(image, center, radius):
    side = max(2, round(3 * radius))
    view = cv.getRectSubPix(image, (side, side), tuple(map(float, center)))
    return cv.resize(view, (24, 24), interpolation=cv.INTER_AREA)


def tensor(views):
    return torch.from_numpy(np.stack(views)).permute(0, 3, 1, 2).float() / 255


def normalize(x):
    channels = x.reshape(len(x), 3, -1)
    return F.normalize((channels - channels.mean(-1, keepdim=True)).flatten(1), dim=1)


@dataclass
class Reference:
    templates: torch.Tensor

    @classmethod
    def learn(cls, views):
        if len(views) < 8:
            raise ValueError("Need at least eight reference components")
        return cls(normalize(tensor(views[:96])[:, :, 4:-4, 4:-4]))

    @classmethod
    def from_images(cls, components, images):
        bank = []
        for im in images[: len(images) // 3]:
            rows = components.locate(im)
            if rows is not None:
                bank.extend(crop(im, p[:2], p[2]) for p in rows[:4])
                if len(bank) >= 96:
                    break
        return cls.learn(bank)

    def fields(self, views):
        result = []
        for batch in tensor(views).split(32):
            patches = F.unfold(batch, 16).transpose(1, 2).reshape(-1, 3, 16, 16)
            z = normalize(patches) @ self.templates.T
            best = z.topk(8, dim=1).values
            features = torch.stack([z.mean(1), z.std(1), best[:, 0], best.mean(1)], 1)
            result.append(features.reshape(len(batch), 9, 9, 4).permute(0, 3, 1, 2))
        return torch.cat(result)


def training(components, images, seed):
    """Use disjoint normal images for the template bank and shifted queries."""
    rng = np.random.default_rng(seed)
    ref = Reference.from_images(components, images)
    queries, labels = [], []
    for im in images[len(images) // 3 :]:
        rows = components.locate(im)
        if rows is None:
            continue
        for x, y, r in rows[:4]:
            for delta in rng.normal(0, 3 / 16, (2, 2)):
                queries.append(crop(im, [x, y] + delta * r, r))
                labels.append(-delta * 8)
    if not queries:
        raise ValueError("No landmark training queries")
    return ref, (ref.fields(queries), torch.tensor(np.stack(labels)).float())


class ShiftNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 1, 1),
            nn.Flatten(),
        )
        self.register_buffer("grid", GRID.clone())

    def forward(self, fields):
        return self.net(fields).softmax(1) @ self.grid

    @classmethod
    def fit(cls, sets, seed, steps=600):
        x = torch.cat([k[0] for k in sets])
        y = torch.cat([k[1] for k in sets])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls()
            opt = torch.optim.Adam(net.parameters(), lr=0.005)
            for _ in range(steps):
                i = torch.randint(len(x), (64,))
                loss = F.mse_loss(net(x[i]), y[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
        return net.eval()


@dataclass
class SharedOffset:
    ref: Reference
    net: ShiftNet

    @torch.no_grad()
    def refine(self, im, rows):
        if rows is None:
            return None
        fields = self.ref.fields([crop(im, p[:2], p[2]) for p in rows])
        out = rows.astype(float, copy=True)
        out[:, :2] += self.net(fields).numpy() * out[:, 2:3] / 8
        return out
