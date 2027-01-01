"""Learn local relationships among color, texture and contrast on normal images."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def describe(image):
    b = cv.resize(image, (640, 440)).astype("f")
    g = cv.cvtColor(b, cv.COLOR_BGR2GRAY)
    # Pool individual channels before measuring relationships between them.
    z = [g, b[:, :, 2] - b[:, :, 0], b[:, :, 1] - g]
    for k in (3, 7, 17, 33):
        z.append(np.log1p(np.abs(g - cv.blur(g, (k, k)))))
    dx = cv.Sobel(g, cv.CV_32F, 1, 0)
    dy = cv.Sobel(g, cv.CV_32F, 0, 1)
    z.extend(
        [
            np.log1p(abs(dx)),
            np.log1p(abs(dy)),
            np.log1p(abs(cv.Laplacian(g, cv.CV_32F))),
        ]
    )
    result = []
    for a in z:
        for size in (9, 25):
            mean = cv.blur(a, (size, size))[2::4, 2::4]
            var = cv.blur(a * a, (size, size))[2::4, 2::4] - mean**2
            result.extend([mean, np.sqrt(var.clip(min=0))])
    return np.stack(result, -1)


def swap(x, group):
    # Each row keeps the measured statistics of each individual channel.
    return torch.where(group, x.roll(1, 0), x)


@torch.random.fork_rng(devices=[])
def train(rows, seed, steps=700):
    torch.manual_seed(seed)
    n = rows.shape[-1]
    net = nn.Sequential(
        nn.Linear(n, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(steps):
        x = rows[torch.randint(len(rows), (512,))]
        groups = torch.randint(0, 4, (512, 1))
        channels = torch.arange(n)[None] // 4
        mask = torch.cat(
            [channels < 3, (channels >= 3) & (channels < 7), channels >= 7], 0
        )
        mix = mask[groups[:, 0] % 3]
        # Include partially corrupted examples with one substituted channel.
        mix = torch.where(groups == 3, channels == torch.randint(n // 4, (512, 1)), mix)
        f = swap(x, mix)
        logits = net(torch.cat([x, f]) + torch.randn(1024, n) * 0.02)
        loss = F.softplus(logits[:512]).mean() + F.softplus(-logits[512:]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


class Consistency:
    def __init__(self, features, seed):
        x = torch.from_numpy(
            np.concatenate([a[::2, ::2].reshape(-1, a.shape[-1]) for a in features])
        )
        self.mean = x.mean(0)
        self.std = x.std(0).clamp_min(0.01)
        z = (x - self.mean) / self.std
        self.net = train(z, seed)
        self.precision = torch.linalg.inv(
            z.T @ z / len(z) + 0.01 * torch.eye(z.shape[1])
        )

    @torch.no_grad()
    def maps(self, features):
        z = (torch.from_numpy(features) - self.mean) / self.std
        return {
            "joint": self.net(z).squeeze(-1).numpy(),
            "distance": ((z @ self.precision) * z).sum(-1).numpy(),
        }


def surface(image):
    g = cv.cvtColor(cv.resize(image, (640, 440)), cv.COLOR_BGR2GRAY).astype("f")
    a = cv.blur(g, (7, 7))
    texture = cv.blur(np.abs(g - a), (11, 11))
    peak = cv.dilate(g, np.ones((13, 13), "B"))
    return np.stack([z[2::4, 2::4] for z in [texture, peak, a, g]])


def support(samples):
    inside = (np.median(samples[:, 2], 0) > 30) & (np.mean(samples[:, 0] > 3, 0) < 0.65)
    a = cv.morphologyEx(inside.astype("B"), cv.MORPH_CLOSE, np.ones((5, 5), "B"))
    return cv.erode(
        a, np.ones((17, 17), "B"), borderType=cv.BORDER_CONSTANT, borderValue=0
    )


def strongest(weights):
    hot = cv.morphologyEx(
        (weights > 0).astype("B"), cv.MORPH_CLOSE, np.ones((3, 3), "B")
    )
    n, labels = cv.connectedComponents(hot)
    scores = np.bincount(labels.ravel(), weights=weights.ravel(), minlength=n)
    best = int(scores.argmax())
    return float(scores[best]), (labels == best) & (best != 0)


class Review:
    def __init__(self, samples, maps):
        self.inside = support(samples)
        self.peak = np.percentile(samples[:, 3], 97)
        self.cut = {
            key: np.percentile(np.stack([m[key] for m in maps]), 99) for key in maps[0]
        }
        self.limit = {}

    def regions(self, sample, maps):
        texture, peak, mean, _ = sample
        eligible = (peak < self.peak) & (mean > 35) & (self.inside > 0)
        weak = eligible * (texture - 3).clip(0, 5)
        weights = {k: (v - self.cut[k]).clip(min=0) for k, v in maps.items()}
        weights["texture"] = weak
        weights["weighted"] = weak * (maps["joint"] + 3).clip(0, 3)
        return {key: strongest(w) for key, w in weights.items()}

    def calibrate(self, samples, maps):
        for sample, m in zip(samples, maps, strict=True):
            for key, (score, _) in self.regions(sample, m).items():
                self.limit[key] = max(score, self.limit.get(key, 0))

    def predict(self, sample, maps, shape):
        result = {}
        for key, (score, mask) in self.regions(sample, maps).items():
            if score <= self.limit[key]:
                result[key] = np.zeros(shape, bool)
            else:
                result[key] = (
                    cv.resize(
                        mask.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST
                    )
                    > 0
                )
        return result
