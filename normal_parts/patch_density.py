"""Fit a joint neural density to local color and rotation-invariant texture."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .data import load_normals
from .fine_surface_check import evaluate_detector


def features(image):
    b, g, r = cv.split(image.astype("f"))
    light = (b + g + r) / 3
    gx = cv.Sobel(light, -1, 1, 0, scale=0.125)
    gy = cv.Sobel(light, -1, 0, 1, scale=0.125)
    energy = gx * gx + gy * gy
    rough = cv.absdiff(light, cv.GaussianBlur(light, (5, 5), 1))
    planes = []
    for n in (7, 19):

        def avg(x, size=n):
            return cv.blur(x, (size, size))[::4, ::4]

        mu = avg(light)
        spread = np.maximum(avg(light**2) - mu**2, 0)
        power = avg(energy)
        coherence = np.hypot(avg(gx * gx - gy * gy), avg(2 * gx * gy)) / (power + 1)
        planes.extend(
            [
                mu,
                avg(b - g),
                avg(r - g),
                np.log1p(spread),
                np.log1p(power),
                coherence,
                np.log1p(avg(rough)),
            ]
        )
    return np.dstack(planes)


class Flow(nn.Module):
    def __init__(self, width=14):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(6):
            layer = nn.Sequential(
                nn.Linear(width // 2, 32),
                nn.SiLU(),
                nn.Linear(32, 32),
                nn.SiLU(),
                nn.Linear(32, width),
            )
            nn.init.zeros_(layer[-1].weight)
            nn.init.zeros_(layer[-1].bias)
            self.layers.append(layer)
            self.register_buffer(f"perm{i}", torch.randperm(width))

    def forward(self, x):
        penalty = 0
        for i, layer in enumerate(self.layers):
            a, b = x[..., getattr(self, f"perm{i}")].chunk(2, -1)
            offset, logscale = layer(a).chunk(2, -1)
            logscale = 1.5 * logscale.tanh()
            x = torch.cat([a, (b - offset) * torch.exp(-logscale)], -1)
            penalty = penalty + logscale.sum(-1)
        return x.square().sum(-1) * 0.5 + penalty


class PatchDensity:
    def __init__(self, model, mean, scale):
        self.model = model
        self.mean = mean
        self.scale = scale
        self.limits = {}

    @classmethod
    def learn(cls, train, val, seed, steps=1600):
        rng = np.random.default_rng(seed)
        samples = []
        for image in train:
            x = features(image).reshape(-1, 14)
            samples.append(x[rng.integers(len(x), size=1024)])
        values = np.concatenate(samples)
        model = cls.fit_samples(values, seed, steps)
        peaks = np.array([[f.max() for f in model.fields(im)] for im in val])
        model.limits["high"] = peaks.max(0).tolist()
        model.limits["typical"] = np.median(peaks, 0).tolist()
        return model

    @classmethod
    def fit_samples(cls, values, seed, steps=1600):
        mean = values.mean(0, dtype=np.float64).astype("f")
        scale = values.std(0, dtype=np.float64).astype("f").clip(1e-3)
        data = torch.from_numpy((values - mean) / scale)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = Flow()
            opt = torch.optim.AdamW(net.parameters(), lr=0.003)
            for i in range(steps):
                if i == steps * 4 // 5:
                    opt.param_groups[0]["lr"] = 0.0006
                batch = data[torch.randint(len(data), (1024,))]
                loss = net(batch + torch.randn_like(batch) * 0.025).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 10, error_if_nonfinite=True)
                opt.step()
        return cls(net.eval(), mean, scale)

    @torch.no_grad()
    def fields(self, image):
        x = torch.from_numpy((features(image) - self.mean) / self.scale)
        score = self.model(x).numpy()
        return [cv.blur(score, (w, w)) for w in (1, 3, 7)]

    def masks(self, image):
        out = {}
        for w, field, high, typical in zip(
            (1, 3, 7),
            self.fields(image),
            self.limits["high"],
            self.limits["typical"],
            strict=True,
        ):
            seed = field > high
            if not seed.any():
                continue
            for ratio in (0, 0.5, 1):
                _, labels = cv.connectedComponents(
                    np.uint8(field > typical + ratio * (high - typical))
                )
                keep = np.unique(labels[seed])
                mask = np.isin(labels, keep[keep != 0])
                out[f"{w}_{ratio}"] = (
                    cv.resize(mask.astype("f"), image.shape[1::-1]) > 0.5
                )
        return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    root = Path(sys.argv[2])
    model = PatchDensity.learn(
        *(load_normals(root / group / "good") for group in ("train", "validation")),
        seed,
    )
    report = evaluate_detector(root, model)
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "xt") as stream:
        json.dump(report, stream, allow_nan=False)
