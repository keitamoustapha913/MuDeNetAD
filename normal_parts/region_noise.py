"""Estimate local novelty by distinguishing normal patches from perturbed examples."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .patch_density import features


def train_net(samples, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor(samples, dtype=torch.float32)
        net = nn.Sequential(
            nn.Linear(x.size(1), 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(1200):
            a = x[torch.randint(len(x), (512,))]
            noisy = a.clone()
            shift = torch.randn(512, 7) * torch.rand(512, 1) * 2
            noisy[:, :14] += shift.repeat(1, 2)
            noisy[256:, :14] = a[torch.randperm(512)[:256], :14]
            positive, negative = net(torch.cat([a, noisy])).chunk(2)
            loss = (
                nn.functional.softplus(positive) + nn.functional.softplus(-negative)
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


class Noise:
    def __init__(self, model, train, val, seed):
        self.masks = model.whole
        shape = self.masks[0].shape
        self.coord = np.indices(shape).transpose(1, 2, 0).astype("f") / np.array(
            shape, dtype="f"
        )
        rng = np.random.default_rng(seed)
        self.roi = np.logical_or.reduce(self.masks)
        samples = []
        for im in train[::3]:
            a = self.encode(im)[self.roi]
            samples.append(a[rng.integers(len(a), size=2048)])
        x = np.vstack(samples)
        self.mean = x.mean(0)
        self.std = x.std(0).clip(0.01)
        self.net = train_net((x - self.mean) / self.std, seed)
        normal = np.stack([self.field(im) for im in val])
        self.limits = np.array([[a[m].max() for m in self.masks] for a in normal]).max(
            0
        )

    def encode(self, im):
        h, w = self.coord.shape[:2]
        return np.dstack([features(im)[:h, :w], self.coord])

    @torch.no_grad()
    def field(self, im):
        x = (self.encode(im) - self.mean) / self.std
        logits = self.net(torch.tensor(x[self.roi])).numpy()[:, 0]
        field = np.full(self.roi.shape, -5.0, "f")
        field[self.roi] = logits
        return cv.blur(field, (3, 3))

    def options(self, im):
        field = self.field(im)
        out = {}
        stats = []
        for i, m in enumerate(self.masks):
            peak = field[m].max()
            stats.append(float(peak))
            for cut in (0.0, 1.0, 2.0):
                _, labels = cv.connectedComponents(np.uint8(m & (field > cut)))
                top = np.unique(labels[m & (field > max(cut, peak * 0.7))])
                top = top[top > 0]
                if not len(top):
                    continue
                mask = np.isin(labels, top)
                out[f"local_{i}_{cut}"] = mask
                if peak > self.limits[i]:
                    out.setdefault(f"alarm_{cut}", np.zeros_like(m))
                    out[f"alarm_{cut}"] |= mask
        return stats, {
            k: cv.resize(np.uint8(m), im.shape[1::-1], interpolation=cv.INTER_NEAREST)
            > 0
            for k, m in out.items()
        }
