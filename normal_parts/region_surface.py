"""Model normal variation within learned material regions at several scales."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .materials import compartments, saturation
from .remnant import largest


def measurements(im):
    x = im.astype("f")
    b, g, r = cv.split(x)
    v = (b + g + r) / 3
    planes = []
    sat = saturation(im).astype("f")
    detail = abs(v - cv.blur(v, (3, 3)))
    for k in (5, 13, 35):

        def avg(z, size=k):
            return cv.blur(z, (size, size))[::3, ::3]

        mu = avg(v)
        dev = np.log1p(np.maximum(avg(v * v) - mu * mu, 0))
        rough = np.log1p(avg(detail))
        planes.extend([mu, avg(b - g), avg(r - g), dev, rough, avg(sat)])
    return np.dstack(planes)


def fit(x, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.from_numpy(x)
        net = nn.Sequential(
            nn.Linear(x.size(-1), 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(1200):
            a = x[torch.randint(len(x), (512,))]
            noisy = a.clone()
            delta = torch.randn(512, 1, 6) * torch.rand(512, 1, 1) * 2
            noisy[:, :18] += (
                delta * torch.tensor([1, 1, 0.65])[None, :, None]
            ).flatten(1)
            noisy[256:, :18] = a[torch.randperm(512)[:256], :18]
            if x.size(1) > 20:
                noisy[384:, :18] = a[384:, :18]
                noisy[384:, 18:20] = a[torch.randperm(512)[:128], 18:20]
            pos, neg = net(torch.cat([a, noisy])).chunk(2)
            loss = (nn.functional.softplus(pos) + nn.functional.softplus(-neg)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


class RegionSurface:
    @classmethod
    def learn(cls, train, val, seed):
        level, parts = compartments(train)
        if len(parts) >= 2:
            return cls(train, val, seed, level, parts)

    def __init__(self, train, val, seed, level, parts):
        self.masks = parts
        h, w = parts[0].shape
        self.areas = [
            16
            * int(
                cv.resize(
                    np.uint8(m), (w // 4, h // 4), interpolation=cv.INTER_NEAREST
                ).sum()
            )
            for m in parts
        ]
        fields = np.stack([texture(im) for im in train[::3]])
        self.mean = fields.mean(0)
        self.std = fields.std(0).clip(1)
        del fields
        self.level = level
        self.parts = [m[::3, ::3] for m in parts]
        self.shape = train.shape[1:3]
        self.roi = np.logical_or.reduce(self.parts)
        self.xy = np.indices(self.roi.shape).transpose(1, 2, 0).astype("f")
        rng = np.random.default_rng(seed)
        samples = []
        summaries = []
        for im in train[::3]:
            x = self.encode(im)
            summaries.append(self.summary(x))
            for m in self.parts:
                v = x[m]
                samples.append(v[rng.integers(len(v), size=1024)])
        a = np.concatenate(samples)
        self.mu = a.mean(0)
        self.sd = a.std(0).clip(0.01)
        self.net = fit((a - self.mu) / self.sd, seed)
        self.center = np.mean(summaries, 0)
        self.scale = np.std(summaries, 0).clip(0.01)
        self.limits = {}
        for im in val:
            scores, _ = self.measure(im)
            for k, v in scores.items():
                self.limits[k] = max(self.limits.get(k, 0), v)

    def refine(self, im, prior):
        scores, opts = self.measure(im)
        sizes = {k: int(v.sum()) for k, v in opts.items()}
        key = choose(
            self.areas, self.limits, scores, sizes, int(np.count_nonzero(prior))
        )
        if key == "clear":
            return np.zeros_like(prior)
        return prior if key is None else opts[key]

    def encode(self, im):
        f = measurements(im)
        return np.dstack([f, self.xy, *self.parts]).astype("f")

    def summary(self, x):
        return np.stack(
            [np.r_[x[m, :18].mean(0), x[m, :18].std(0)] for m in self.parts]
        )

    @torch.no_grad()
    def measure(self, im):
        x = self.encode(im)
        z = (
            self.net(torch.from_numpy((x[self.roi] - self.mu) / self.sd))
            .numpy()
            .ravel()
        )
        field = np.full(self.roi.shape, -8, "f")
        field[self.roi] = z
        scores = {}
        out = {}
        diff = (self.summary(x) - self.center) / self.scale
        scores["summary"] = float(np.linalg.norm(diff, axis=1).max())
        scores["extreme"] = float(abs(diff).max())
        rough, sat = (texture(im) - self.mean) / self.std
        filled = close(saturation(im) > self.level)
        for j, m in enumerate(self.masks):
            out[f"fill{j}"] = filled & m
            for name, signal in [("rough", rough), ("smooth", -rough), ("pale", -sat)]:
                key = f"{name}{j}"
                out[key] = largest(close(m & (signal > 3)) & m)
                scores[key] = int(out[key].sum())
        for name, size in [("fine", 3), ("broad", 9)]:
            source = cv.blur(field, (size, size))
            for j, m in enumerate(self.parts):
                key = f"{name}{j}"
                candidate = peak_component(source, m)
                out[key] = (
                    cv.resize(
                        np.uint8(candidate),
                        self.shape[::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                )
                scores[key] = float(source[m].max())
                scores[key + "Mass"] = float(source[candidate].sum())
        return scores, out


def texture(im):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    return np.stack(
        [
            cv.blur(abs(g - cv.blur(g, (5, 5))), (15, 15)),
            cv.blur(saturation(im), (9, 9)),
        ]
    )


def close(mask):
    return cv.morphologyEx(np.uint8(mask), cv.MORPH_CLOSE, np.ones((9, 9), "uint8")) > 0


def peak_component(source, m):
    active = (source > 0) & m
    if not active.any():
        return active
    _, labels = cv.connectedComponents(np.uint8(active))
    return labels == labels.flat[np.where(m, source, -np.inf).argmax()]


def choose(areas, limits, scores, sizes, prior, mode="full"):
    """Return a replacement mask name, or None to retain the earlier map."""
    if mode == "before":
        return None
    if mode in ("full", "local", "fill"):
        for j, area in enumerate(areas):
            key = f"fill{j}"
            if prior == area and sizes[key] > 0.85 * area:
                return key
    if (
        mode == "full"
        and prior > sum(areas)
        and all(scores[k] <= v for k, v in limits.items())
    ):
        return "clear"
    small = prior < 0.005 * min(areas)
    candidates = {}
    for j, area in enumerate(areas):
        local = {}
        if mode in ("full", "local", "texture"):
            for name in ("pale", "smooth", "rough"):
                key = f"{name}{j}"
                if small or (
                    name == "pale"
                    and scores["extreme"] <= limits["extreme"]
                    and prior < 0.5 * area
                    and prior > sizes[key]
                ):
                    local[key] = scores[key] / max(1.5 * limits[key], 0.005 * area)
        if small and mode in ("full", "local", "neural"):
            for name in ("fine", "broad"):
                key = f"{name}{j}"
                local[key] = max(
                    scores[k] / max(limits[k], 1e-6) for k in (key, key + "Mass")
                )
        candidates.update(
            {k: v for k, v in local.items() if 0 < sizes[k] <= 0.2 * area}
        )
    return (
        max(candidates, key=candidates.get)
        if max(candidates.values(), default=0) > 1
        else None
    )
