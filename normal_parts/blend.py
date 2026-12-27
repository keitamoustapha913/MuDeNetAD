"""Learn recurring patch populations within a moving material boundary."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .repeatable import features

MODES = ("amount", "clusters", "full")


class Population:
    def __init__(self, train, val, seed):
        bank = np.vstack(train)[::20]
        self.mean = bank.mean(0)
        self.std = bank.std(0).clip(1e-4)
        z = (bank - self.mean) / self.std
        cv.setRNGSeed(seed)
        _, _, centers = cv.kmeans(z, 8, None, (3, 50, 0.001), 3, cv.KMEANS_PP_CENTERS)
        self.centers = torch.tensor(centers)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(z.shape[1], 32), nn.SiLU(), nn.Linear(32, 8))
            opt = torch.optim.AdamW(net.parameters(), lr=0.01)
            x = torch.tensor(z)
            labels = torch.cdist(x, self.centers).argmin(1)
            for _ in range(500):
                j = torch.randint(len(x), (512,))
                loss = nn.functional.cross_entropy(net(x[j]), labels[j])
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.net = net.eval()
        self.low = np.min([self.count(v) for v in (*train, *val)], axis=0)

    @torch.no_grad()
    def count(self, v):
        x = torch.tensor((v - self.mean) / self.std)
        hard = torch.cdist(x, self.centers).argmin(1).bincount(minlength=8)
        soft = self.net(x).softmax(-1).sum(0)
        return np.stack([np.full(8, len(v)), hard.numpy(), soft.numpy()])

    def ratios(self, v):
        return ((self.count(v) + 1) / (self.low + 1)).min(1)


class Blend:
    def __init__(self, model, train, val, seed):
        self.model = model
        self.indices = [
            i for i, j in enumerate(model.parents) if model.parents.count(j) > 1
        ]
        records = [self.patches(im)[0] for im in (*train, *val)] if self.indices else []
        self.populations = {}
        for i in self.indices:
            data = [r[i] for r in records]
            if min(map(len, data)) and sum(map(len, data[: len(train)])) >= 160:
                self.populations[i] = Population(
                    data[: len(train)], data[len(train) :], seed
                )

    def patches(self, im):
        label = self.model.prob(im).argmax(2)
        x = features(im)[:, :, :7]
        masks = {
            i: self.model.whole[self.model.parents[i]] & (label == i)
            for i in self.indices
        }
        return {i: x[m] for i, m in masks.items()}, masks

    def options(self, im):
        if not self.populations:
            return {}
        data, masks = self.patches(im)
        ratios = {i: p.ratios(data[i]) for i, p in self.populations.items()}
        out = {}
        for j, key in enumerate(MODES):
            regions = [masks[i] for i, r in ratios.items() if r[j] < 0.5]
            if regions and np.any(regions):
                out[key] = (
                    cv.resize(
                        np.uint8(np.logical_or.reduce(regions)),
                        im.shape[1::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                )
        return out

    def predict(self, im, prior):
        if prior.any():
            return prior
        return self.options(im).get("full", prior)
