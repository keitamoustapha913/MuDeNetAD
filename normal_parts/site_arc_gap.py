"""Learn angular gaps by erasing sectors in normal compact parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .site_partial_component import broad_warning, candidates


def polar(im, pts, side):
    angles = np.arange(128) * 2 * np.pi / 128
    r = np.arange(0, side // 2)
    grid = (
        pts[:, None, None]
        + np.stack([np.cos(angles), np.sin(angles)], 1)[None, :, None, :]
        * r[None, None, :, None]
    )
    return (
        cv.remap(
            cv.cvtColor(im, cv.COLOR_BGR2GRAY),
            grid.reshape(-1, len(r), 2).astype("f"),
            None,
            cv.INTER_LINEAR,
        )
        .reshape(len(pts), 128, -1)
        .astype("f")
    )


def collect(ims, model):
    out = []
    for im in ims:
        r, _ = candidates(model, [im])
        out.append(
            (
                r[0, : model.population.count],
                polar(im, r[0, : model.population.count, 1:], len(model.pattern)),
            )
        )
    return [np.stack(x) for x in zip(*out)]


def fit_network(data, seed):
    from torch import nn

    x = torch.from_numpy(data).flatten(0, 1) / 255
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        n = nn.Sequential(
            nn.Conv1d(x.shape[-1], 32, 5, padding=2, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(32, 32, 5, dilation=4, padding=8, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(32, 1, 5, dilation=3, padding=6, padding_mode="circular"),
        )
        opt = torch.optim.AdamW(n.parameters(), lr=0.004)
        for _ in range(550):
            t = x[torch.randint(len(x), (32,))]
            a = torch.arange(t.shape[1])[None, :]
            dis = ((a - torch.randint(t.shape[1], (len(t), 1)) + 64) % 128 - 64).abs()
            gap = (torch.rand(len(t), 1) * 8 + 2 - dis).sigmoid()[:, :, None]
            fill = t[:, :, :6].mean(2, keepdim=True) + 0.012 * torch.randn_like(t)
            stop = (torch.rand(len(t), 1, 1) * 0.22 + 0.78) * t.shape[2]
            u = gap * (stop - torch.arange(t.shape[2])).sigmoid()
            cut = t * (1 - u) + fill * u
            z = n(torch.cat([t, cut]).transpose(1, 2))[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(
                z, torch.cat([torch.zeros_like(gap), gap])[:, :, 0]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return n.eval()


@torch.no_grad()
def predict_angles(n, p):
    x = torch.from_numpy(p).flatten(0, 1).transpose(1, 2) / 255
    return torch.cat([n(z)[:, 0] for z in x.split(128)]).numpy().reshape(p.shape[:-1])


def contrast_drop(p):
    d = p[..., p.shape[-1] // 2 : round(p.shape[-1] * 0.78)].mean(-1)
    z = sum(np.roll(d, j, axis=-1) for j in range(-1, 2)) / 3
    return np.maximum.reduce(
        [np.minimum(np.roll(z, k, -1), np.roll(z, -k, -1)) - z for k in range(3, 14)]
    )


def measures(net, p):
    logits = predict_angles(net, p)
    contrast = contrast_drop(p)
    neural = logits.max(-1)
    direct = contrast.max(-1)
    combined = direct * torch.from_numpy(neural).sigmoid().numpy()
    return logits, np.stack((neural, direct, combined), axis=-1)


def outline(shape, point, logits, radii):
    y, x = np.ogrid[: shape[0], : shape[1]]
    dx = x - point[0]
    dy = y - point[1]
    angles = np.rint(np.arctan2(dy, dx) * (len(logits) / (2 * np.pi))).astype(
        int
    ) % len(logits)
    r = np.hypot(dx, dy)
    return (r >= radii[0]) & (r <= radii[1]) & (logits[angles] > -np.log(4))


@dataclass
class ArcGap:
    net: torch.nn.Module
    radii: tuple
    limits: np.ndarray

    @classmethod
    def learn(cls, model, train, validation, seed):
        if len(model.pattern) < 16:
            return None
        _, x = collect(train, model)
        rows, v = collect(validation, model)
        return cls.fit(x, rows, v, model.population.cutoff, seed)

    @classmethod
    def fit(cls, x, rows, v, cutoff, seed):
        profile = np.median(x, axis=(0, 1, 2))
        active = np.flatnonzero(profile > (profile.max() + profile.min()) / 2)
        ok = rows[:, :, 0] > cutoff
        if (
            len(active) < 2
            or active[0] == 0
            or active[-1] == len(profile) - 1
            or not ok.any()
        ):
            return None
        net = fit_network(x, seed)
        _, values = measures(net, v)
        return cls(net, (int(active[0]), int(active[-1])), values[ok].max(0))

    def predict(self, model, image, prior, method=2):
        if not broad_warning(model, prior):
            return prior
        rows, x = collect([image], model)
        logits, values = measures(self.net, x)
        confident = rows[0, :, 0] > model.population.cutoff
        scores = np.where(confident, values[0, :, method], -np.inf)
        i = int(scores.argmax())
        if scores[i] <= self.limits[method]:
            return prior
        mask = outline(prior.shape, rows[0, i, 1:], logits[0, i], self.radii)
        return mask if mask.any() else prior
