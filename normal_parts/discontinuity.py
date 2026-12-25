"""Learn local surface discontinuities from randomly corrupted normal crops."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def corrupt(crop, rng):
    n = len(crop)
    alpha = np.zeros((n, n), np.float32)
    center = tuple(rng.integers(n // 4, 3 * n // 4, size=2).tolist())
    length = rng.integers(5, n // 3)
    width = rng.integers(1, length + 1)
    angle = rng.uniform(0, 180)
    cv.ellipse(alpha, center, (int(length), int(width)), angle, 0, 360, 1, -1)
    alpha = cv.GaussianBlur(alpha, (9, 9), rng.uniform(0.4, 2))
    alpha *= rng.uniform(0.5, 1.0)
    mode = rng.integers(4)
    if mode == 0:
        altered = np.flip(crop, axis=1)
    elif mode == 1:
        altered = rng.uniform(0, 255, size=3)
    else:
        altered = crop.astype("f") + rng.choice([-1, 1]) * rng.uniform(40, 140)
        if mode == 2:
            altered += rng.normal(0, 35, size=3)
        altered = altered.clip(0, 255)
    return (crop + (altered - crop.astype("f")) * alpha[..., None]).astype(
        "uint8"
    ), alpha


class SurfaceNet(nn.Module):
    def __init__(self, channels=3):
        super().__init__()

        def layer(i, o, stride=1):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, stride, padding=1, bias=False),
                nn.BatchNorm2d(o),
                nn.SiLU(),
            )

        self.first = nn.Sequential(layer(channels, 16, 2), layer(16, 16))
        self.context = nn.Sequential(
            layer(16, 24, 2), layer(24, 24), layer(24, 24), layer(24, 24)
        )
        self.head = nn.Sequential(layer(40, 16), layer(16, 16), nn.Conv2d(16, 1, 1))

    def logits(self, x):
        local = self.first(x.permute(0, 3, 1, 2).float() / 128 - 1)
        context = F.interpolate(
            self.context(local),
            size=local.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return self.head(torch.cat([local, context], 1))

    def forward(self, x):
        return self.logits(x)[:, 0]

    @classmethod
    def learn(cls, images, seed, steps=1600, *, damage=corrupt, clean_every=5):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = cls(images.shape[-1]).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        batch, n = 24, 64
        x = np.empty((batch, n, n, images.shape[-1]), "uint8")
        target = np.empty((batch, n, n), "f")
        for step in range(steps):
            if step == steps * 4 // 5:
                opt.param_groups[0]["lr"] = 0.0006
            for i, (k, y, u) in enumerate(
                rng.integers(
                    [len(images), images.shape[1] - n + 1, images.shape[2] - n + 1],
                    size=(batch, 3),
                )
            ):
                crop = images[k, y : y + n, u : u + n]
                x[i], target[i] = crop, 0
                if i % clean_every:
                    x[i, :, :, :3], target[i] = damage(crop[:, :, :3], rng)
            pred = model(torch.from_numpy(x))
            truth = F.avg_pool2d(torch.from_numpy(target), 2)
            loss = F.binary_cross_entropy_with_logits(
                pred, truth, pos_weight=torch.tensor(5.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()

    @torch.no_grad()
    def raw(self, im):
        return self(torch.from_numpy(im[None]))[0].numpy()

    def calibrate(self, validation):
        peaks = [self.raw(im).max() for im in validation]
        self.limit = float(np.quantile(peaks, 0.97))

    def predict(self, im):
        values = self.raw(im)
        # Grow from rare peaks into neighboring pixels within two logit units.
        _, labels = cv.connectedComponents(np.uint8(values > self.limit - 2))
        keep = np.unique(labels[values > self.limit])
        # A long textured edge can connect many unrelated regions. Bound
        # growth by the largest synthetic radius at the output resolution.
        distance = cv.distanceTransform(np.uint8(values <= self.limit), cv.DIST_L2, 5)
        mask = np.isin(labels, keep) & (distance <= 10)
        return cv.resize(
            np.float32(mask), im.shape[1::-1], interpolation=cv.INTER_NEAREST
        )
