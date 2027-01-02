"""Measure and reduce sensitivity to the order of discovered groups."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_fissure as cut


def paired(nets, crops):
    return np.stack([cut.scores(net, crops) for net in nets], axis=1)


def examples(nets, bank, seed):
    """Match the same clean and edited crops across both orders."""
    rng = np.random.default_rng(seed)
    roles = []
    clean = []
    edits = []
    truth = []
    for role in sorted(bank, key=lambda r: len(bank[r])):
        for c in bank[role]:
            altered, m = cut.slit(c, c, rng)
            roles.append(role)
            clean.append(c)
            edits.append(altered)
            truth.append(m)
    if clean:
        yield from zip(
            roles, truth, paired(nets, clean), paired(nets, edits), strict=True
        )


def features(z, avg):
    """Pool minima and maxima across predictors after subtracting their own baselines."""
    raw = z
    delta = z - avg

    def pool(x):
        return np.stack([cv.blur(a, (5, 5)) for a in x])

    return np.stack(
        [v for a in [raw, delta, pool(raw), pool(delta)] for v in [a.min(0), a.max(0)]],
        -1,
    )


@torch.random.fork_rng(devices=[])
def fit(rows, mu, seed):
    torch.manual_seed(seed)
    x = []
    y = []
    for r, m, a, b in rows:
        for z, t in [(a, np.zeros_like(m)), (b, m)]:
            f = features(z, mu[r])
            # Retain hard negatives, all positives and a regular sample of quiet areas.
            ids = (z.max(0) > -2) | t[::2, ::2]
            ids[::4, ::4] = True
            x.append(f[ids])
            y.append(t[::2, ::2][ids])
    X = torch.tensor(np.concatenate(x))
    Y = torch.tensor(np.concatenate(y)).float()

    net = nn.Sequential(nn.Linear(X.shape[1], 12), nn.SiLU(), nn.Linear(12, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for i in range(500):
        idx = torch.randint(len(X), (512,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(X[idx]).flatten(), Y[idx]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def combine(z):
    return {
        "original": z[0],
        "reverse": z[1],
        "average": z.mean(0),
        "minimum": z.min(0),
        "maximum": z.max(0),
    }


@dataclass
class Study:
    parts: list
    nets: tuple
    controls: dict
    mean: dict
    fusion: nn.Module
    peak: float

    @classmethod
    def learn(cls, images, valid, seed):
        original = cut.Fissure.learn(images, valid, seed)
        if original is None:
            return None
        bank = cut.collect(images, original.parts)
        if len(bank) < 2:
            return None
        crops = [c for row in reversed(list(bank.values())) for c in row]
        reverse = cut.surface.train(crops, crops, seed, steps=800, edit=cut.slit)
        return cls.calibrate(
            original.parts,
            (original.net, reverse),
            bank,
            cut.collect(valid, original.parts),
            seed,
        )

    @classmethod
    def calibrate(cls, parts, nets, bank, validation, seed):
        train = {r: paired(nets, row) for r, row in bank.items()}
        val = {r: paired(nets, row) for r, row in validation.items() if r in train}

        def reductions(rows):
            return {r: combine(z.swapaxes(0, 1)) for r, z in rows.items()}

        a, b = reductions(train), reductions(val)
        controls = {
            key: cut.Calibration.learn(
                {r: f[key] for r, f in a.items()}, {r: f[key] for r, f in b.items()}
            )
            for key in next(iter(a.values()))
        }
        mean = {r: z.mean(0) for r, z in train.items()}
        fusion = fit(examples(nets, bank, seed + 1000), mean, seed)
        study = cls(parts, nets, controls, mean, fusion.eval(), 0.0)
        study.peak = max(
            float(study.response(r, z).max())
            for data in (train, val)
            for r, row in data.items()
            for z in row
        )
        return study

    @torch.no_grad()
    def response(self, role, z):
        return (
            self.fusion(torch.from_numpy(features(z, self.mean[role])))
            .squeeze(-1)
            .numpy()
        )

    def patches(self, role, z, width):
        for name, f in combine(z).items():
            active = self.controls[name].triggers(role, f)["joint"]
            yield name, cut.surface.outline(f, active, width)
        learned = self.response(role, z)
        yield "learned", cut.surface.outline(learned, learned > self.peak, width)

    def options(self, image, prior):
        out = dict.fromkeys(("prior", *self.controls, "learned"), prior)
        if prior.any():
            return out
        for role, crops in cut.groups(image, self.parts):
            if role not in self.mean:
                continue
            fields = paired(self.nets, [crop[-1] for crop in crops])
            for (x, y, w, _), z in zip(crops, fields, strict=True):
                for name, p in self.patches(role, z, w):
                    if p is not None:
                        if out[name] is prior:
                            out[name] = prior.copy()
                        out[name][y : y + w, x : x + w] |= p
        return out
