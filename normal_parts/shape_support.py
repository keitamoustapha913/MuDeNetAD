"""Recognize occupied material from grayscale shape despite unfamiliar color."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ShapeSupport(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 12, 5, padding=2),
            nn.SiLU(),
            nn.Conv2d(12, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, dilation=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, dilation=4, padding=4),
            nn.SiLU(),
            nn.Conv2d(16, 8, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, 1, 1),
        )

    def forward(self, x):
        return self.net(x[:, None])[:, 0]

    @staticmethod
    def gray(im):
        return cv.resize(
            cv.cvtColor(im, cv.COLOR_BGR2GRAY),
            None,
            fx=0.5,
            fy=0.5,
            interpolation=cv.INTER_AREA,
        )

    @classmethod
    def learn(cls, images, observations, seed, steps=350):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        crops = []
        for im, item in zip(images, observations, strict=True):
            left = item.start
            right = left + item.middle.shape[1]
            gray = cls.gray(im[:, left:right])
            target = cv.resize(
                np.float32(item.middle > 0),
                gray.shape[::-1],
                interpolation=cv.INTER_AREA,
            )
            if min(gray.shape) < 48:
                continue
            for _ in range(5):
                x = rng.integers(gray.shape[1] - 47)
                y = np.nonzero(target[:, x + 24])[0]
                if not len(y):
                    continue
                start = int(
                    np.clip(np.median(y) - rng.integers(10, 38), 0, gray.shape[0] - 48)
                )
                crops.append(
                    np.stack(
                        [
                            gray[start : start + 48, x : x + 48],
                            target[start : start + 48, x : x + 48],
                        ]
                    )
                )
        if not crops:
            return None
        data = torch.from_numpy(np.stack(crops))
        model = cls().to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for _ in range(steps):
            batch = data[torch.randint(len(data), (16,))]
            x, mask = batch.unbind(1)
            x = x / 255
            # Recolor the visible material to separate its outline from its palette.
            alpha = torch.rand(16, 1, 1) * mask
            x = x * (1 - alpha) + torch.rand(16, 1, 1) * alpha
            x = (x - 0.5) * 2 + torch.randn(16, 1, 1) * 0.08
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(
                logits, mask, pos_weight=torch.tensor(2.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()

    @torch.no_grad()
    def support(self, image):
        gray = self.gray(image)
        y = (
            self(torch.tensor(gray[None], dtype=torch.float32) / 127.5 - 1)
            .sigmoid()[0]
            .numpy()
        )
        return cv.resize(y, image.shape[1::-1]) > 0.5

    def calibrate(self, images, observations):
        # A recognizable shape must span a substantial fraction of the
        # columns normally covered by material in held-out good examples.
        fractions = []
        for im, item in zip(images, observations, strict=True):
            left = item.start
            right = left + item.middle.shape[1]
            fractions.append(self.support(im[:, left:right]).any(0).mean())
        self.minimum = max(0.5, 0.8 * min(fractions))

    def present(self, image):
        support = self.support(image)
        return support if support.any(0).mean() >= self.minimum else None
