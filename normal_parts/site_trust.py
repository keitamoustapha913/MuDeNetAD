"""Learn when component surface warnings are likely on healthy photos."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .site_surround import Surround, patches, proposal, scores, strongest


def context(points):
    """The final entry is the spare candidate, outside the expected count."""
    q = points[:, :-1, 2].astype("f")
    rank = np.broadcast_to(np.linspace(0, 1, q.shape[1], dtype="f"), q.shape)
    return np.stack((rank, q), axis=-1).reshape(-1, 2)


class Risk(nn.Module):
    """A weaker landmark or worse rank cannot lower the false alarm score."""

    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(2, 8)
        self.out = nn.Linear(8, 1)
        self.register_buffer("direction", torch.tensor([1.0, -1.0]))

    def forward(self, x):
        h = nn.functional.linear(
            x * self.direction, self.hidden.weight.abs(), self.hidden.bias
        )
        return nn.functional.linear(
            h.tanh(), self.out.weight.abs(), self.out.bias
        ).flatten()


@dataclass
class Gate:
    mean: np.ndarray
    scale: np.ndarray
    net: Risk | None
    reject_all: bool
    ranked: bool

    @classmethod
    def learn(cls, points, flags, seed, ranked=True):
        a = context(points)
        if len(a) != len(flags):
            raise ValueError("Missing component labels")
        mean = a.mean(0)
        scale = a.std(0).clip(0.01)
        gate = cls(mean, scale, None, bool(flags.all()), ranked)
        if not flags.any() or flags.all():
            return gate
        x = gate.inputs(points)
        y = torch.from_numpy(flags)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = Risk()
            opt = torch.optim.AdamW(net.parameters(), lr=0.025)
            for _ in range(400):
                a = net(x)
                loss = (
                    nn.functional.softplus(-a[y]).mean()
                    + nn.functional.softplus(a[~y]).mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        gate.net = net.eval()
        return gate

    def inputs(self, points):
        x = (context(points) - self.mean) / self.scale
        if not self.ranked:
            x[:, 0] = 0
        return torch.from_numpy(x)

    @torch.no_grad()
    def accept(self, points):
        x = self.inputs(points)
        if self.net is None:
            return np.full(len(x), not self.reject_all)
        return self.net(x).numpy() < 0


PAIRS = {"primary": 42, "repeat": 13}


@dataclass
class Trust:
    surround: Surround
    gates: dict

    @classmethod
    def fit(cls, surround, train):
        points, a = patches(train, surround.model)
        gates = {}
        for tag, seed in PAIRS.items():
            nets, thresholds = surround.predictors[tag]
            fields = scores(nets, a)
            flags = np.array(
                [
                    any(strongest(f, w)[0] > t for w, t in thresholds.items())
                    for f in fields
                ]
            )
            gates[tag] = Gate.learn(points, flags, seed)
            gates[tag + "_score"] = Gate.learn(points, flags, seed, False)
        return cls(surround, gates)

    def methods(self):
        return [*self.gates, "agreement"]

    def options(self, im):
        model = self.surround.model
        points, a = patches([im], model)
        out = {}
        for tag in PAIRS:
            nets, thresholds = self.surround.predictors[tag]
            fields = scores(nets, a)
            for name in (tag, tag + "_score"):
                keep = self.gates[name].accept(points)
                selected = np.vstack([points[0, :-1][keep], points[0, -1:]])
                out[name] = proposal(
                    fields[keep],
                    selected,
                    model.radius,
                    im.shape[:2],
                    thresholds,
                    -np.inf,
                )
        out["agreement"] = out["primary"] & out["repeat"]
        return {k: v for k, v in out.items() if v.any()}

    def refine(self, im, previous):
        return (
            previous if previous.any() else self.options(im).get("agreement", previous)
        )
