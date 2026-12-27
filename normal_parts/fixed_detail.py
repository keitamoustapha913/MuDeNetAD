"""Learn missing fine detail from locally smoothed normal images."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def planes(im):
    x = cv.blur(cv.cvtColor(im, cv.COLOR_BGR2GRAY), (3, 3)).astype("f")
    return np.dstack([x, x - cv.blur(x, (17, 17))])


def reference(train):
    # Derive a signed local contrast direction and its typical normal range.
    mean = np.zeros_like(train[0], dtype=np.float64)
    sq = mean.copy()
    for x in train:
        mean += x
        sq += x * x
    mean /= len(train)
    sd = np.sqrt((sq / len(train) - mean**2).clip(0))
    return np.dstack([mean, sd]).astype("f")


def features(x, ref):
    mu, contrast, sd, spread = ref.T
    sign = np.sign(contrast)
    light = (mu - x[:, 0]) * sign
    loss = (contrast - x[:, 1]) * sign
    return np.float32(
        np.column_stack(
            [
                abs(contrast) / 32,
                sd / 32,
                spread / 16,
                light / 32,
                loss / 32,
                light / (sd + 2),
                loss / (spread + 2),
                abs(x[:, 1]) / 32,
            ]
        )
    )


def samples(bank, ref, seed):
    rng = np.random.default_rng(seed)
    ids = np.flatnonzero(abs(ref[:, :, 1]) > ref[:, :, 3])
    if not len(ids):
        return None
    ids = rng.choice(ids, 65536)
    y, x = np.unravel_index(ids, ref.shape[:2])
    a = bank[rng.integers(len(bank), size=len(ids)), y, x]
    b = a.copy()
    # Replace the central value by its neighborhood mean, removing local contrast.
    b[:, 0] -= b[:, 1]
    b[:, 1] = 0
    b += rng.normal(0, 3, size=b.shape)
    return np.stack([features(v, ref[y, x]) for v in (a, b)])


def learn(groups, seed):
    bank = torch.from_numpy(
        np.concatenate([g for g in groups if g is not None], axis=1)
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(8, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(900):
            a, b = net(bank[:, torch.randint(bank.shape[1], (512,))]).unbind()
            loss = (nn.functional.softplus(a) + nn.functional.softplus(-b)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


def mass(field):
    _, label = cv.connectedComponents(np.uint8(field > 0))
    total = np.bincount(label.ravel(), weights=field.clip(0).ravel())
    total[0] = 0
    return total[label]


class FixedDetail:
    def __init__(self, ref, net, val):
        self.ref = ref
        self.net = net
        self.valid = abs(ref[:, :, 1]) > ref[:, :, 3]
        self.limits = {}
        for im in val:
            for name, m in self.maps(im).items():
                self.limits[name] = max(self.limits.get(name, 0.0), float(m.max()))

    @torch.no_grad()
    def maps(self, im):
        x = planes(im)
        valid = self.valid & (
            (self.ref[:, :, 1] - x[:, :, 1]) * np.sign(self.ref[:, :, 1])
            > self.ref[:, :, 3]
        )
        f = features(x[valid], self.ref[valid])
        result = {}
        for name, value in [
            ("contrast", f[:, 6] - 2),
            ("learned", self.net(torch.from_numpy(f)).numpy().ravel()),
        ]:
            a = np.zeros(x.shape[:2], "f")
            a[valid] = value
            result[name] = mass(a)
        return result

    def predict(self, im):
        return {
            name: m > self.limits[name]
            for name, m in self.maps(im).items()
            if m.max() > self.limits[name]
        }
