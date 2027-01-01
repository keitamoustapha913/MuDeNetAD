"""Predict a visible connection without using color at inference."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .linked import chroma


def gray(image):
    return (
        cv.resize(
            cv.cvtColor(image, cv.COLOR_BGR2GRAY),
            None,
            fx=0.5,
            fy=0.5,
            interpolation=cv.INTER_AREA,
        ).astype("f")
        / 255
    )


def windows(v):
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(v, ((5, 5), (10, 10)), mode="reflect"), (11, 21)
    )


def examples(span, train, seed):
    rng = np.random.default_rng(seed)
    x, y = [], []
    for im in train:
        im = np.rot90(im, span.turn)
        (l, r), mask, _ = span.observe(im, span.detect(im))
        if not mask.any():
            continue
        v = gray(im[:, l:r])
        inside = (
            cv.resize(mask.astype("f"), v.shape[::-1], interpolation=cv.INTER_AREA)
            > 0.5
        )
        a, b = np.where(inside)
        if not len(a):
            continue
        idx = rng.integers(len(a), size=96)
        rows, cols = a[idx], b[idx]
        rows[32:64] = np.clip(rows[32:64] + rng.integers(-10, 11, 32), 0, len(v) - 1)
        rows[64:] = rng.integers(len(v), size=32)
        x.append(windows(v)[rows, cols])
        y.append(windows(inside)[rows, cols])
    return torch.from_numpy(np.concatenate(x)).flatten(1), torch.from_numpy(
        np.concatenate(y)
    ).flatten(1)


@torch.random.fork_rng(devices=[])
def fit(x, y, seed, augment):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 64),
        nn.SiLU(),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(600):
        i = torch.randint(len(x), (384,))
        inp = x[i]
        if augment:
            edited = (inp - inp.mean(1, keepdim=True)) * 0.3 + torch.rand(len(i), 1)
            inp = torch.where(
                y[i] & (torch.rand(len(i), 1) < 0.6), edited.clamp(0, 1), inp
            )
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(inp)[:, 0], y[i, x.shape[1] // 2].float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


class Bridge:
    def __init__(self, span, train, seed, *, controls=True):
        self.span = span
        x, y = examples(span, train, seed)
        self.nets = {"aug": fit(x, y, seed, True)}
        if controls:
            self.nets["plain"] = fit(x, y, seed, False)

    @torch.no_grad()
    def options(self, image):
        im = np.rot90(image, self.span.turn)
        b = self.span.detect(im)
        if len(b) != 2:
            return {}
        (l, r), _, _ = self.span.observe(im, b)
        v = gray(im[:, l:r])
        x = torch.from_numpy(windows(v).copy()).flatten(2)
        out = {}
        for name, net in self.nets.items():
            prob = net(x)[:, :, 0].sigmoid().numpy()
            for cutoff in (0.2, 0.5, 0.8):
                binary = (prob > cutoff).astype("B")
                n, ids, stats, _ = cv.connectedComponentsWithStats(binary)
                if n < 2:
                    continue
                i = 1 + int(stats[1:, 2].argmax())
                mask = np.zeros(im.shape[:2], bool)
                mask[:, l:r] = (
                    cv.resize(
                        (ids == i).astype("B"),
                        (r - l, len(im)),
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                )
                out[name + str(int(cutoff * 10))] = (
                    float(stats[i, 2] / v.shape[1]),
                    float((chroma(im)[mask] > self.span.threshold).mean()),
                    np.rot90(mask, -self.span.turn),
                )
        return out


def visible_link(width, color):
    return width > 0.75 and color < 0.1
