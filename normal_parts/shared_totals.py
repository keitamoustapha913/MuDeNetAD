"""Learn conserved visual totals and decompose them into patch contributions."""

import torch
from torch import nn

from .conserved import support


def blocks(x):
    return x.reshape(len(x), 4, 8, 4, 8, -1).transpose(2, 3).reshape(len(x), 16, 64, -1)


def flatten(x):
    return x.reshape(len(x), 4, 4, 8, 8, -1).transpose(2, 3).reshape(len(x), 1024, -1)


class Totals(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.incoming = nn.Linear(width, 32, bias=False)
        self.outgoing = nn.Linear(32, 8, bias=False)

    def forward(self, x):
        return self.outgoing(torch.nn.functional.silu(self.incoming(x)))

    def explain(self, x):
        # Split each hidden response over its terms using the same sigmoid gate.
        z = self.incoming(x)
        return self.outgoing(z * z.sum(2, keepdim=True).sigmoid())


def loss(z):
    diff = z - z.mean(0)
    flat = diff.flatten(0, 1)
    norm = flat.square().sum(0).clamp_min(1e-6).sqrt()
    ratio = (diff.sum(1) / norm).square().sum(0)
    corr = (flat / norm).T @ (flat / norm)
    return ratio.mean() + 0.1 * (corr - torch.eye(z.shape[-1])).square().sum() / len(
        ratio
    )


@torch.random.fork_rng(devices=[])
def fit(groups, seed, shuffled=False, steps=1400):
    torch.manual_seed(seed)
    net = Totals(groups[0].shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for i in range(steps):
        bank = groups[i % len(groups)]
        ids = torch.randint(len(bank), (96, 16))
        if not shuffled:
            ids = ids[:, :1]
        z = net(bank[ids, torch.arange(16)])
        objective = loss(z)
        opt.zero_grad()
        objective.backward()
        opt.step()
    return net.eval()


class Reference:
    def __init__(self, train):
        self.center = train.mean(0)
        self.scale = (
            blocks(train - self.center)
            .sum(2)
            .std((0, 1), unbiased=False)
            .clamp_min(0.1)
        )

    def inputs(self, bank):
        return blocks((bank - self.center) / self.scale)

    @torch.no_grad()
    def maps(self, net, bank):
        return torch.cat([flatten(net.explain(self.inputs(x))) for x in bank.split(12)])


def stability(x):
    z = blocks(x).sum(2)
    d = z - z.mean(0)
    return d.sum(1).square().sum(0) / d.square().sum((0, 1)).clamp_min(1e-8)


class Projection:
    def __init__(self, train, valid):
        self.center = train.mean(0)
        self.spread = train.std(0, unbiased=False)
        self.ratios = stability(valid)
        self.order = self.ratios.argsort()
        self.limits = (valid - self.center).sum(1).abs().amax(0).clamp_min(1e-5)
        self.regions = [support(v.reshape(32, 32).numpy()) for v in self.spread.T]

    def predict(self, sample):
        diff = sample - self.center
        delta = diff.sum(0)
        scores = delta.abs() / self.limits
        for count in (1, 4, 8):
            ids = self.order[:count]
            j = int(ids[scores[ids].argmax()])
            if scores[j] > 1:
                yield f"support{count}", self.regions[j]
                local = diff[:, j] * delta[j].sign() > self.spread[:, j] * 2
                yield f"local{count}", local.reshape(32, 32).numpy()


class SharedDetector:
    """One encoder and relation model, with healthy references per deployment."""

    def __init__(self, encoder, net):
        self.encoder = encoder
        self.net = net

    @classmethod
    def learn(cls, groups, seed):
        from .conserved import encode, learn

        encoder = learn(groups, seed)
        summaries = []
        for group in groups:
            bank = torch.from_numpy(encode(encoder, group))
            summaries.append(Reference(bank).inputs(bank).sum(2))
        return cls(encoder, fit(summaries, seed))

    def calibrate(self, train, valid):
        from .conserved import encode

        bank = torch.from_numpy(encode(self.encoder, train))
        held = torch.from_numpy(encode(self.encoder, valid))
        ref = Reference(bank)
        projection = Projection(ref.maps(self.net, bank), ref.maps(self.net, held))
        return ref, projection

    def predict(self, image, calibration, method="support1"):
        import cv2 as cv
        import numpy as np

        from .conserved import encode, inputs

        if method not in {
            f"{kind}{n}" for kind in ("support", "local") for n in (1, 4, 8)
        }:
            raise ValueError("Unknown projection")
        ref, projection = calibration
        sample = torch.from_numpy(encode(self.encoder, inputs(image)[None]))
        fields = ref.maps(self.net, sample)[0]
        mask = dict(projection.predict(fields)).get(method)
        if mask is None:
            return np.zeros(image.shape[:2], bool)
        return cv.resize(mask.astype("f"), image.shape[1::-1]) > 0.5
