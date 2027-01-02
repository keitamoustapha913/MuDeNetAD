"""Learn contiguous material regions and compare their appearance distributions."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_atlas as at
from . import shared_rimloss as previous


def features(im):
    a = cv.resize(im, (160, 128), interpolation=cv.INTER_AREA).astype("f") / 255
    l = cv.cvtColor(a, cv.COLOR_BGR2GRAY)
    b = cv.blur(a, (5, 5))
    v = []
    for k in [3, 9, 17]:
        v.extend(
            [
                cv.blur(l, (k, k)),
                np.sqrt(np.maximum(0, cv.blur(l * l, (k, k)) - cv.blur(l, (k, k)) ** 2))
                * 4,
            ]
        )
    return np.dstack([b, b[:, :, 2] - b[:, :, 0], *v])


def bank(images):
    return torch.from_numpy(np.stack([features(im).reshape(-1, 10) for im in images]))


@torch.random.fork_rng(devices=[])
def fit(x, seed, slots=12):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 48),
        nn.SiLU(),
        nn.Linear(48, 48),
        nn.SiLU(),
        nn.Linear(48, slots),
        nn.Softmax(-1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for j in range(600):
        i = torch.randperm(len(x))[:12]
        loc = torch.randint(x.shape[1], (256,))
        z = net(x[i[:, None], loc])
        avg = z[:6].mean(0)
        score = at.affinity(z[6:], avg)
        loss = -score.log().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def regions(net, x):
    with torch.no_grad():
        ref = np.stack([net(a).numpy().reshape(128, 160, -1) for a in x]).mean(0)
    out = []
    for p in ref.transpose(2, 0, 1):
        mask = (p > 0.35).astype("B")
        opened = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((7, 7), "B"))
        _, cc, stats, _ = cv.connectedComponentsWithStats(opened)
        for j, (_, _, w, h, n) in enumerate(stats[1:], 1):
            if n >= 0.07 * mask.size and n >= 0.5 * w * h:
                out.append(cc == j)
    return out


def embed(x, masks):
    # Fixed random Fourier features approximate a Gaussian similarity kernel.
    proj = torch.randn(10, 64, generator=torch.Generator().manual_seed(0)) * 0.7
    out = []
    for mask in masks:
        vals = []
        for chunk in x.split(16):
            f = chunk[:, mask.flatten()] @ proj
            vals.append(torch.cat([f.sin().mean(1), f.cos().mean(1)], 1))
        out.append(torch.cat(vals))
    return torch.stack(out)


def distances(query, reference):
    return (
        torch.cdist(query, reference, compute_mode="donot_use_mm_for_euclid_dist")
        .sort(2)
        .values[:, :, :5]
        .mean(2)
    )


@dataclass
class Blends:
    masks: list
    mean: torch.Tensor
    scale: torch.Tensor
    reference: torch.Tensor
    limit: torch.Tensor

    @classmethod
    def learn(cls, images, valid, seed):
        x = bank(images)
        mean = x.mean((0, 1))
        scale = x.std((0, 1)).clamp_min(1e-5)
        x = (x - mean) / scale
        masks = regions(fit(x, seed), x)
        if len(masks) < 2:
            return None
        ref = embed(x, masks)
        checks = embed((bank(valid) - mean) / scale, masks)
        limit = distances(checks, ref).amax(1).clamp_min(1e-5)
        return cls(masks, mean, scale, ref, limit)

    def predict(self, image):
        query = embed((bank([image]) - self.mean) / self.scale, self.masks)
        changed = (distances(query, self.reference)[:, 0] > 1.5 * self.limit).numpy()
        mask = np.any(np.stack(self.masks) & changed[:, None, None], axis=0)
        expanded = cv.dilate(mask.astype("B"), np.ones((13, 13), "B"))
        return (
            cv.resize(expanded, image.shape[1::-1], interpolation=cv.INTER_NEAREST) > 0
        )


def variability(images, masks, interior=True):
    """Compare local variation to fixed structure and whole-region shifts."""
    grid = np.stack(
        [cv.resize(im, (160, 128), interpolation=cv.INTER_AREA) for im in images]
    ).astype("f")
    values = []
    for mask in masks:
        # An exterior texture can vary just like a mixture of loose parts.
        if interior and (mask[[0, -1]].any() or mask[:, [0, -1]].any()):
            continue
        pixels = grid[:, mask]
        local = float(pixels.std(0).mean())
        fixed = float(pixels.mean(0).std(0).mean())
        shift = float(pixels.mean(1).std(0).mean())
        values.append((local, fixed, shift))
    return values


def loose_material(local, fixed, shift):
    return local > max(5 * fixed, 3 * shift, 1)


def exchangeable(values):
    # Within a loose mixture the average image is nearly uniform and
    # individual pixels vary much more than the overall mix does.
    return sum(loose_material(*row) for row in values) >= 2


def select(images, model):
    if model is not None and exchangeable(variability(images, model.masks)):
        return model
    return None


@dataclass
class Inspector:
    base: previous.Inspector
    blends: Blends | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            previous.Inspector.learn(sources, images, valid, seed),
            select(images, Blends.learn(images, valid, seed)),
        )

    def predict(self, image):
        if self.blends is None:
            return self.base.predict(image)
        mask = self.blends.predict(image)
        return mask if mask.any() else self.base.predict(image)
