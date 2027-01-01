"""Learn patch families with recurring local support across healthy photos."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .mixture import colors
from .repeatable import Repeatable


@torch.random.fork_rng(devices=[])
def fit(x, seed, method):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 8))
    centers = nn.Parameter(
        x.flatten(0, 1)[torch.randperm(x.shape[0] * x.shape[1])[:8]].clone()
    )
    opt = torch.optim.AdamW([*net.parameters(), centers], lr=0.01)
    gen = torch.Generator().manual_seed(seed + 1)
    if method == "shuffle":
        x = x.flatten(0, 1)[
            torch.randperm(x.shape[0] * x.shape[1], generator=gen)
        ].view_as(x)
    for _ in range(500):
        photo = torch.randint(len(x), (16, 1))
        sample = x[photo, torch.randint(x.shape[1], (16, 128))]
        prob = net(sample).softmax(-1)
        loss = (prob * (sample[:, :, None] - centers).square().mean(-1)).sum(-1).mean()
        loss = loss + 0.1 * (8 * prob.mean((0, 1)) - 1).square().mean()
        if method != "plain":
            # Encourage at least one convincing match to each type per photograph.
            loss = loss - 0.1 * prob.amax(1).clamp_min(1e-6).log().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


class Presence:
    def __init__(self, x, v, mask, seed, method):
        self.mask = mask
        bank = torch.from_numpy(x[:, mask][:, ::5].copy())
        self.center = bank.mean((0, 1))
        self.spread = bank.std((0, 1)).clamp_min(1e-4)
        self.net = fit((bank - self.center) / self.spread, seed, method)
        rows = np.stack([self.measure(im) for group in (x, v) for im in group])
        self.floor = rows.min(0)
        self.focus = float(np.median(np.median(rows[:, 1], axis=0)))

    @torch.no_grad()
    def measure(self, x):
        p = (
            self.net((torch.from_numpy(x[self.mask]) - self.center) / self.spread)
            .softmax(-1)
            .numpy()
        )
        field = np.zeros((*self.mask.shape, 8), "f")
        field[self.mask] = p
        local = cv.blur(field, (7, 7))[self.mask]
        return np.stack((p.mean(0), local.max(0), (local**2).mean(0)))

    def scores(self, x):
        z = self.measure(x)
        values = np.divide(
            z, self.floor, out=np.ones_like(z), where=self.floor > 1e-8
        ).min(1)

        return np.append(values, values[2] if self.focus > 0.5 else 1.0)


class Mixture:
    @classmethod
    def learn(cls, train, valid, seed, methods=("present",)):
        base = Repeatable.learn(train, valid, seed)
        if base is None:
            return None
        obj = cls()
        obj.base = base
        x, v = [np.stack([colors(im) for im in group]) for group in (train, valid)]
        obj.models = {
            method: [
                Presence(x, v, r.mask, seed, method) for r in base.groups["learned"]
            ]
            for method in methods
        }
        return obj

    def evidence(self, im):
        x = colors(im)
        scores, _ = self.base.options(im)
        return scores["core"], {
            k: np.stack([r.scores(x) for r in models]).tolist()
            for k, models in self.models.items()
        }

    def masks(self, shape):
        return [
            cv.resize(r.mask.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST)
            > 0
            for r in self.base.groups["learned"]
        ]

    def predict(self, image, prior=None, *, method="present", index=3, factor=0.5):
        chosen = select(*self.evidence(image), method, index, factor)
        out = np.zeros(image.shape[:2], bool)
        for mask, keep in zip(self.masks(out.shape), chosen, strict=True):
            if keep:
                out |= mask
        return out if prior is None or out.any() else prior


def select(core, signals, method, index, factor):
    active = np.array(core) > 1
    if not active.any() and method != "core":
        active = np.asarray(signals[method])[:, index] < factor
    return active
