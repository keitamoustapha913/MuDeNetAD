"""Learn localized color shifts on normal mobile scenes."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .color_abundance import RelativeAbundance, grow


def chroma(im):
    b, g, r = cv.split(
        cv.resize(
            im.astype("f"),
            (im.shape[1] // 2, im.shape[0] // 2),
            interpolation=cv.INTER_AREA,
        )
    )
    return np.stack(
        [
            (g - 100) / 64,
            abs(g - cv.blur(g, (5, 5))) / 15,
            (r - b) / 16,
            (g - (r + b) * 0.5) / 8,
        ],
        0,
    )


def stainnet(train, seed):
    nn = torch.nn
    data = torch.tensor(np.stack([chroma(im) for im in train]))
    n, _, h, w = data.shape
    size = 40
    batch = 24
    t = torch.arange(size)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Conv2d(4, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 8, 3, dilation=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(8, 1, 1),
        ).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for _ in range(500):
            ids = torch.randint(n, (batch, 1, 1))
            y = torch.randint(h - size + 1, (batch, 1, 1)) + t[:, None]
            x = torch.randint(w - size + 1, (batch, 1, 1)) + t
            z = data[ids, :, y, x].permute(0, 3, 1, 2)
            u = t - torch.rand(batch, 1, 1) * size
            v = t[:, None] - torch.rand(batch, 1, 1) * size
            a = torch.rand(batch, 1, 1) * np.pi
            q = (u * a.cos() + v * a.sin()) / (4 + 15 * torch.rand(batch, 1, 1))
            p = (v * a.cos() - u * a.sin()) / (3 + 9 * torch.rand(batch, 1, 1))
            target = (1 - q * q - p * p).mul(3).clamp(0, 1) * (
                torch.rand(batch, 1, 1) > 0.25
            )
            phi = torch.rand(batch, 1, 1) * 2 * np.pi
            strength = 0.75 + torch.rand(batch, 1, 1) * 3
            z[:, 2] += target * phi.cos() * strength
            z[:, 3] += target * phi.sin() * strength
            pred = model(z)[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(
                pred, target, pos_weight=torch.tensor(2.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def stainprob(net, im):
    return cv.resize(
        net(torch.from_numpy(chroma(im))[None])[0, 0].sigmoid().numpy(),
        im.shape[:2][::-1],
    )


def proposals(fields, limits):
    masks = [grow(f, t, 0.25) for f, t in zip(fields, limits, strict=True)]
    return None if any(m is None for m in masks) else masks


def connected(prob, core):
    n, labels = cv.connectedComponents(np.uint8(prob > 0.5))
    counts = np.bincount(labels[core], minlength=n)
    counts[0] = 0
    return counts[labels] > max(10, 0.02 * core.sum())


@dataclass
class Chroma:
    names = ("chroma_small", "chroma_scale", "chroma_guard", "chroma_neural")
    model: object
    abundance: RelativeAbundance
    radius: int

    @classmethod
    def learn(cls, area, train, val, seed):
        if (
            area is None
            or not len(train)
            or not len(val)
            or min(train[0].shape[:2]) < 80
        ):
            return None
        return cls(
            stainnet(train[::4], seed),
            RelativeAbundance.learn(train, val),
            area.inv.pop.radius,
        )

    def review(self, prior, fields, masks, prob):
        small, middle, wide = masks
        strong = fields[0].max() > 5 * self.abundance.limits["peaks"][0]
        if prior.any() and prior.sum() < self.radius**2 and not strong:
            return [prior] * len(self.names)
        neural = connected(prob, middle)
        consensus = (small & neural).sum() > 0.7 * small.sum()
        scale = small if strong else wide
        guarded = scale
        if (
            (small & prior).sum() > 0.9 * small.sum()
            and (wide & prior).sum() > 0.85 * prior.sum()
            and abs(int(prior.sum()) - int(middle.sum())) < 0.2 * middle.sum()
        ):
            guarded = prior
            refined = prior
        elif consensus:
            refined = (small | neural) & middle if strong else (middle | neural) & wide
        else:
            refined = scale
        return [small, scale, guarded, refined]

    def options(self, im, prior):
        if prior.sum() > im.shape[0] * im.shape[1] / 20:
            return [prior] * len(self.names)
        fields = self.abundance.fields(im)
        masks = proposals(fields, self.abundance.limits["peaks"])
        if masks is None:
            return [prior] * len(self.names)
        return self.review(prior, fields, masks, stainprob(self.model, im))
