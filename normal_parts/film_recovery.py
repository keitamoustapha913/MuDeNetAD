"""Recover component interiors under neutral overlays from normal pixel labels."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .nested import mask_centers


@dataclass
class Foreground:
    net: nn.Module
    part: np.ndarray
    count: int
    lower: float

    @classmethod
    def learn(cls, inventory, train, seed, steps=800):
        rng = np.random.default_rng(seed)
        y, x = np.where(inventory.part)
        samples = []
        labels = []
        for im in train:
            idx = rng.integers(len(y), size=1024)
            color = im[y[idx], x[idx]]
            sat = cv.cvtColor(color[:, None], cv.COLOR_BGR2HSV)[:, 0, 1]
            samples.append(color)
            labels.append(sat > inventory.level)
        values = torch.tensor(np.vstack(samples), dtype=torch.float32) / 255
        target = torch.tensor(np.concatenate(labels), dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(3, 24),
                nn.SiLU(),
                nn.Linear(24, 16),
                nn.SiLU(),
                nn.Linear(16, 1),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.01)
            for _ in range(steps):
                idx = torch.randint(len(values), (1024,))
                color = values[idx]
                alpha = torch.rand(len(idx), 1) * 0.4
                neutral = torch.rand(len(idx), 1) * 0.4 + 0.6
                altered = color + (neutral - color) * alpha
                loss = nn.functional.binary_cross_entropy_with_logits(
                    net(altered)[:, 0], target[idx]
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        return cls(net.eval(), inventory.part, inventory.count, inventory.lower)

    @torch.no_grad()
    def locate(self, im):
        mask = np.zeros(self.part.shape, "B")
        mask[self.part] = (
            self.net(torch.tensor(im[self.part], dtype=torch.float32) / 255)[:, 0] > 0
        ).numpy()
        rows = mask_centers(mask, self.part)[: self.count]
        if len(rows) == self.count and rows[-1, 2] >= 0.75 * self.lower:
            return rows
        return None
