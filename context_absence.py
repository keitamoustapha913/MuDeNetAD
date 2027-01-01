"""Learn which local brightness profiles belong at each registered position."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from context_density import project
from context_region import RegionRule
from normal_parts.data import translate


def gray(image):
    return image.min(2).astype("f") / 255


def register(x, ref):
    pad = max(1, round(min(x.shape) * 0.04))
    field = cv.matchTemplate(x, ref[pad:-pad, pad:-pad], cv.TM_CCOEFF_NORMED)
    _, _, _, (u, v) = cv.minMaxLoc(field)
    shift = (pad - u, pad - v)
    return translate(x, shift), shift


def view(x):
    return np.stack([x, *[cv.dilate(x, np.ones((w, w), np.uint8)) for w in (3, 7)]], -1)


def prepare(images):
    raw = [gray(x) for x in images]
    ref = np.mean(raw, axis=0)
    for _ in range(2):
        aligned = [register(x, ref)[0] for x in raw]
        ref = np.mean(aligned, axis=0)
    return ref, torch.from_numpy(np.stack([view(x) for x in aligned]))


def features(x, mean, dev):
    return torch.cat([x, mean, dev, (mean - x) / dev], -1)


@torch.random.fork_rng(devices=[])
def learn(bank, seed, steps=700):
    torch.manual_seed(seed)
    mean = bank.mean(0)
    dev = bank.std(0, unbiased=False).clamp_min(0.025)
    net = nn.Sequential(
        nn.Linear(12, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    n, h, w, _ = bank.shape
    for _ in range(steps):
        ids = [torch.randint(d, (1024,)) for d in (n, h, w)]
        x = bank[tuple(ids)]
        mu = mean[tuple(ids[1:])]
        sigma = dev[tuple(ids[1:])]
        donor = x[torch.randperm(len(x))]
        use = donor[:, -1] < x[:, -1]
        logits = net(
            features(torch.cat((x, donor)), mu.repeat(2, 1), sigma.repeat(2, 1))
        ).flatten()
        a, b = logits.chunk(2)
        loss = F.softplus(a).mean() + (
            F.softplus(-b) * use
        ).sum() / use.sum().clamp_min(1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), mean, dev


class AbsenceReview:
    def __init__(self, ref, bank, valid, seed):
        self.ref = ref
        self.net, self.mean, self.dev = learn(bank, seed)
        held = [self.field(x)[0] for x in valid]
        self.rule = RegionRule(np.stack(held), False)

    @torch.no_grad()
    def field(self, image):
        aligned, shift = register(gray(image), self.ref)
        x = torch.from_numpy(view(aligned))
        field = self.net(features(x, self.mean, self.dev)).squeeze(-1).numpy()
        return field, shift

    def options(self, image, shape):
        f, (u, v) = self.field(image)
        mask = self.rule.predict(f)
        return [
            project(
                cv.warpAffine(
                    part.astype("uint8"),
                    np.float32([[1, 0, -u], [0, 1, -v]]),
                    f.shape[::-1],
                ),
                shape,
            )
            for part in (
                mask,
                mask & (self.ref > np.median(self.ref)),
                mask & (self.ref > cv.blur(self.ref, (11, 11))),
            )
        ]

    def predict(self, image, shape):
        return self.options(image, shape)[0]
