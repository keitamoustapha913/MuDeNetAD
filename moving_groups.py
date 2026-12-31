"""Learn appearance groups and predict their inventory from other groups."""

import numpy as np
import torch
from torch import nn


class Appearance(nn.Module):
    def __init__(self, c, k=8):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(c, 32), nn.SiLU(), nn.Linear(32, k))
        self.decode = nn.Linear(k, c, bias=False)

    @classmethod
    def fit(cls, train, seed, steps=600):
        data = torch.as_tensor(train, dtype=torch.float32).reshape(-1, train.shape[-1])
        mean = data.mean(0)
        std = data.std(0, unbiased=False).clamp_min(0.01)
        x = (data - mean) / std
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls(x.shape[1])
            net.register_buffer("mean", mean)
            net.register_buffer("std", std)
            opt = torch.optim.AdamW(net.parameters(), lr=0.008)
            for _ in range(steps):
                cells = x[torch.randint(len(x), (1024,))]
                weights = net.encode(cells).softmax(-1)
                error = (net.decode(weights) - cells).square().mean()
                marginal = weights.mean(0)
                diversity = (marginal * marginal.log()).sum() - (
                    weights * weights.clamp_min(1e-8).log()
                ).sum(1).mean()
                loss = error + 0.1 * diversity
                opt.zero_grad()
                loss.backward()
                opt.step()
        return net.eval()

    @torch.no_grad()
    def assign(self, data):
        x = (torch.as_tensor(data, dtype=torch.float32) - self.mean) / self.std
        return self.encode(x).softmax(-1).numpy()


def describe(data, weights):
    n, h, w, _ = data.shape
    y, x = np.mgrid[:h, :w].astype("f")
    y, x = y / h, x / w
    coords = np.stack([x, y, x * x, y * y, x * y], -1)
    values = np.concatenate(
        [data, data**2, np.broadcast_to(coords, (n, h, w, 5))], axis=-1
    )
    a = weights.reshape(n, h * w, -1).transpose(0, 2, 1)
    mass = a.sum(-1, keepdims=True)
    stats = (a @ values.reshape(n, h * w, -1)) / mass.clip(1e-6)
    return np.concatenate([mass / (h * w), stats], axis=-1)


class Inventory(nn.Module):
    def __init__(self, k, c):
        super().__init__()
        self.predict = nn.Sequential(
            nn.Linear(k * (c + 1), 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, c),
        )

    def forward(self, x, target):
        mask = nn.functional.one_hot(target, x.shape[1]).bool().unsqueeze(-1)
        return self.predict(
            torch.cat([x.masked_fill(mask, 0), mask.float()], -1).flatten(1)
        )

    @classmethod
    def fit(cls, data, seed, steps=450):
        x = torch.tensor(data, dtype=torch.float32)
        mean = x.mean(0)
        scale = x.std(0, unbiased=False).clamp_min(0.0005)
        x = (x - mean) / scale
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls(*x.shape[1:])
            net.register_buffer("mean", mean)
            net.register_buffer("scale", scale)
            opt = torch.optim.AdamW(net.parameters(), lr=0.003)
            for _ in range(steps):
                batch = x[torch.randint(len(x), (128,))]
                target = torch.randint(x.shape[1], (len(batch),))
                loss = (
                    (net(batch, target) - batch[torch.arange(len(batch)), target])
                    .square()
                    .mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        return net.eval()

    @torch.no_grad()
    def errors(self, data):
        x = (torch.as_tensor(data, dtype=torch.float32) - self.mean) / self.scale
        y = torch.stack(
            [self(x, torch.full((len(x),), i)) for i in range(x.shape[1])], 1
        )
        return {
            k: v.square().mean(2).numpy()
            for k, v in [
                ("mean", x),
                ("conditional", x - y),
                ("shuffled", x - y.roll(1, 0)),
            ]
        }


def project(weights, valid, query):
    labels = weights.argmax(-1)
    active = query > valid.max(0)
    return active[np.arange(len(labels))[:, None, None], labels]


def exclusive(weights):
    return np.eye(weights.shape[-1], dtype="f")[weights.argmax(-1)]


def run(train, valid, test, seed, disjoint=False):
    net = Appearance.fit(train, seed)
    soft = [net.assign(x) for x in (train, valid, test)]
    template = soft[0].mean(0)
    out = {}
    diagnostics = {}
    for mode in ("moving", "fixed"):
        weights = (
            soft
            if mode == "moving"
            else [np.broadcast_to(template, w.shape) for w in soft]
        )
        if disjoint:
            weights = [exclusive(w) for w in weights]
        a, b, c = [
            describe(x, w) for x, w in zip((train, valid, test), weights, strict=True)
        ]
        if disjoint:
            # Exclude occupancy since the other masses determine the hidden one.
            a, b, c = (features[:, :, 1:] for features in (a, b, c))
        model = Inventory.fit(a, seed)
        v, q = model.errors(b), model.errors(c)
        diagnostics[mode] = {key: float(value.mean()) for key, value in v.items()}
        for key in ("mean", "conditional"):
            out[mode + "_" + key] = project(weights[2], v[key], q[key])
    return out, diagnostics
