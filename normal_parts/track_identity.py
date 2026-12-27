"""Learn whether the expected patch is still visible despite a weak template match."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def crop(im, box):
    x, y, w, h = box
    return (
        cv.resize(
            im[y : y + h, x : x + w], (12, 12), interpolation=cv.INTER_AREA
        ).astype("f")
        / 127.5
        - 1
    )


class Identity:
    def __init__(self, train, val, box, outer, seed):
        self.box = box
        x, y, w, h = box
        rng = np.random.default_rng(seed)
        points = np.argwhere(outer)
        points = points[
            (abs(points[:, 0] - y - h // 2) > h) | (abs(points[:, 1] - x - w // 2) > w)
        ]
        good = np.stack([crop(im, box) for im in train])
        if not len(points):
            self.limit = np.zeros(2)
            self.net = None
            return
        elsewhere = []
        for im in train:
            for v, u in points[rng.integers(len(points), size=3)]:
                a = int(np.clip(u - w // 2, 0, im.shape[1] - w))
                b = int(np.clip(v - h // 2, 0, im.shape[0] - h))
                elsewhere.append(crop(im, (a, b, w, h)))
        self.mean = good.mean((0, 1, 2))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            pools = [torch.tensor(np.stack(elsewhere)), torch.tensor(good)]
            self.net = nn.Sequential(
                nn.Flatten(), nn.Linear(good[0].size, 32), nn.SiLU(), nn.Linear(32, 1)
            )
            opt = torch.optim.AdamW(self.net.parameters(), lr=0.003)
            labels = torch.arange(2, dtype=torch.float32).repeat_interleave(64)
            for _ in range(250):
                inputs = torch.cat([p[torch.randint(len(p), (64,))] for p in pools])
                inputs += 0.03 * torch.randn((len(inputs), 1, 1, 3))
                loss = nn.functional.binary_cross_entropy_with_logits(
                    self.net(inputs).flatten(), labels
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.net.eval()
        self.limit = np.max([self.scores(im) for im in val], axis=0)

    @torch.no_grad()
    def scores(self, im):
        if self.net is None:
            return np.zeros(2)
        a = crop(im, self.box)
        return np.array(
            [
                np.linalg.norm(a.mean((0, 1)) - self.mean),
                -self.net(torch.from_numpy(a[None])).item(),
            ]
        )
