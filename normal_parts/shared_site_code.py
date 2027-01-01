"""Estimate which neural patch codes are typical at each image location."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def patches(im):
    x = im.astype("f")
    g = cv.cvtColor(x, cv.COLOR_BGR2GRAY)
    b, _, r = cv.split(x)
    low = cv.blur(g, (5, 5))
    values = np.stack(
        [g, r - g, g - b, abs(g - low), abs(low - cv.blur(low, (17, 17)))], -1
    )
    small = cv.blur(values, (4, 4))[2::4, 2::4]
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(small, ((1, 1), (1, 1), (0, 0)), mode="reflect"), (3, 3), axis=(0, 1)
    ).reshape(*small.shape[:2], 45)


@torch.random.fork_rng(devices=[])
def fit(train, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(
        np.concatenate(
            [
                v[rng.integers(len(v), size=512)]
                for im in train
                for v in [patches(im).reshape(-1, 45)]
            ]
        )
    )
    std, mean = torch.std_mean(x, 0)
    std = std.clamp_min(1)
    x = (x - mean) / std
    net = nn.Sequential(
        nn.Linear(45, 48),
        nn.SiLU(),
        nn.Linear(48, 12),
        nn.Linear(12, 48),
        nn.SiLU(),
        nn.Linear(48, 45),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(1100):
        v = x[torch.randint(len(x), (256,))]
        loss = (net(v + 0.12 * torch.randn_like(v)) - v).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net[:3], mean, std


def distribution(codes):
    center = codes.mean(0)
    x = codes - center
    cov = torch.einsum("nhwi,nhwj->hwij", x, x) / len(x)
    ridge = cov.diagonal(dim1=-2, dim2=-1).mean().clamp_min(0.001) * 0.02
    return center, torch.linalg.inv(cov + ridge * torch.eye(codes.shape[-1]))


def distance(z, reference):
    mean, inv = reference
    d = z - mean
    return torch.einsum("...i,...ij,...j->...", d, inv, d).clamp_min(0).sqrt().numpy()


class SiteCode:
    def __init__(self, train, valid, seed):
        self.encoder, self.mean, self.std = fit(train, seed)
        codes = torch.stack([self.encode(im) for im in train[::3]])
        self.local = distribution(codes)
        self.global_ref = distribution(codes.reshape(-1, 1, 1, 12)[::8])
        self.limit = np.max([self.maps(im).max((1, 2)) for im in valid], 0)

    @torch.no_grad()
    def encode(self, im):
        return self.encoder((torch.from_numpy(patches(im)) - self.mean) / self.std)

    def maps(self, im):
        codes = self.encode(im)
        g = distance(codes, self.global_ref)
        l = distance(codes, self.local)
        return np.stack(
            [cv.blur(m, (s, s)) for m in (g, l, np.sqrt(g * l)) for s in (1, 3, 7)]
        )

    def predict(self, im):
        for j, (f, t) in enumerate(zip(self.maps(im), self.limit)):
            if f.max() <= t:
                continue
            large = cv.resize(f, im.shape[1::-1])
            for pct in (35, 55, 75):
                _, labels = cv.connectedComponents(
                    (large > large.max() * pct / 100).astype("B")
                )
                yield (
                    f"{j}_{pct}",
                    (
                        round(float(f.max() / max(t, 1e-6)), 4),
                        labels == labels.flat[large.argmax()],
                    ),
                )
