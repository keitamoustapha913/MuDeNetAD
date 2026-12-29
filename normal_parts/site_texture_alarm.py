"""Learn a dense material-change alarm from synthetic smooth occlusions."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_material_reconstruction import describe, interiors
from .site_texture_loss import crop, edit, response, segment, train_boundary


def examples(train, regions, seed, n=768):
    rng = np.random.default_rng(seed)
    sites = [np.argwhere(r) for r in regions]
    xs = []
    ys = []
    for i in range(n):
        a = sites[i % len(sites)]
        im = crop(train[rng.integers(len(train))], a[rng.integers(len(a))])
        if i % 4:
            im, mask = edit(im, rng)
        else:
            mask = np.zeros(im.shape[:2], "f")
        xs.append(describe(im))
        ys.append(cv.resize(mask.astype("f"), (24, 24), interpolation=cv.INTER_AREA))
    return np.stack(xs), np.stack(ys)


def encode(x):
    x = x.reshape(*x.shape[:-1], 3, 5)
    y = np.concatenate(
        [x[..., :3] / 64 - 2, np.log(x[..., 3:].clip(0.01)) - np.array([3, 1], "f")], -1
    )
    return torch.from_numpy(y.reshape(*y.shape[:-2], 15)).permute(0, 3, 1, 2)


def train_alarm(train, regions, seed, steps=400):
    data, labels = examples(train, regions, seed)
    x = encode(data)
    y = torch.from_numpy(labels)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(15, 24, 1),
            nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, dilation=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(16, 1, 3, padding=1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            i = torch.randint(len(x), (24,))
            logits = net(x[i])[:, 0, 4:-4, 4:-4]
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, y[i, 4:-4, 4:-4]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def alarm_field(net, features):
    return net(encode(features[None]))[0, 0].numpy()


def agreement(nets, features):
    return np.minimum.reduce([alarm_field(net, features) for net in nets])


def signals(nets, features, regions, fused):
    neural = agreement(nets, features)
    for region in regions:
        values = [neural[region]]
        if fused:
            values.append(response(features, region)[region])
        yield np.stack(values, axis=-1)


@dataclass
class TextureAlarm:
    regions: list[np.ndarray]
    limits: np.ndarray
    nets: list[nn.Module]
    boundary: nn.Module
    scales: list[np.ndarray]

    @classmethod
    def learn(cls, parts, train, validation, seed, mode="neural"):
        if not len(train) or not len(validation):
            return None
        regions = list(interiors(parts, describe(train[0]).shape[:2]))
        if not regions:
            return None
        nets = [
            train_alarm(train, regions, seed + i)
            for i in range(2 if mode == "paired" else 1)
        ]
        rows = [[] for _ in regions]
        for images in (train, validation):
            for image in images:
                for bank, values in zip(
                    rows,
                    signals(nets, describe(image), regions, mode == "fused"),
                    strict=True,
                ):
                    bank.append(values)
        scales = []
        limits = []
        for bank in rows:
            # Standardize the two scores within each material. Subtracting a
            # constant mean would shift both the maximum and the test score.
            scale = (
                np.vstack(bank[: len(train)]).std(0, dtype=np.float64).clip(1e-6)
                if mode == "fused"
                else np.ones(1)
            )
            scales.append(scale)
            limits.append(max((row / scale).sum(1).max() for row in bank))
        return cls(
            regions,
            np.array(limits),
            nets,
            train_boundary(train, regions, seed),
            scales,
        )

    def predict(self, image, prior):
        if prior.any():
            return prior
        fields = signals(
            self.nets, describe(image), self.regions, len(self.scales[0]) == 2
        )
        result = np.zeros_like(prior)
        for region, limit, scale, values in zip(
            self.regions, self.limits, self.scales, fields, strict=True
        ):
            scores = (values / scale).sum(1)
            if scores.max() <= limit:
                continue
            point = np.argwhere(region)[scores.argmax()]
            result |= segment(self.boundary, image, point)
        return result
