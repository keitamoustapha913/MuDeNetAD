"""Learn narrow, elongated occlusions from healthy image patches."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_breaks as previous
from . import shared_experts as experts


def threadedit(x, rng):
    h, w = x.shape[:2]
    a, b = rng.integers(10, w - 10, 2)
    theta = rng.random() * np.pi
    u, v = np.rint(
        np.array([np.cos(theta), np.sin(theta)]) * rng.uniform(16, 65)
    ).astype(int)
    mask = cv.line(
        np.zeros((h, w), "f"),
        (int(a - u), int(b - v)),
        (int(a + u), int(b + v)),
        1,
        int(rng.integers(1, 6)),
    )
    al = cv.GaussianBlur(mask, (0, 0), rng.uniform(0.4, 1.3))[..., None]
    z = (
        rng.uniform(0, 255, 3) * 0.35
        + rng.uniform(0, 165)
        + rng.normal(0, 9, (h, w, 1))
    )
    return np.clip(x * (1 - al) + z * al, 0, 255).astype("B"), mask


def threadinput(ims):
    t = torch.from_numpy(np.stack(ims)).float().permute(0, 3, 1, 2) / 127.5 - 1
    d = t - nn.functional.avg_pool2d(t, 7, 1, 3, count_include_pad=False)
    return torch.cat([t, d * 4], 1)


@torch.random.fork_rng(devices=[])
def threadtrain(ims, seed, steps=400):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = nn.Sequential(
        nn.Conv2d(6, 16, 5, 2, 2),
        nn.ReLU(),
        nn.Conv2d(16, 24, 3, 1, 1),
        nn.ReLU(),
        nn.Conv2d(24, 24, 3, 1, 2, dilation=2),
        nn.ReLU(),
        nn.Conv2d(24, 24, 3, 1, 4, dilation=4),
        nn.ReLU(),
        nn.Conv2d(24, 16, 3, 1, 6, dilation=6),
        nn.ReLU(),
        nn.Conv2d(16, 1, 1),
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    for j in range(steps):
        batch = []
        for i in rng.integers(len(ims), size=12):
            im = ims[i]
            a, b = rng.integers(np.array(im.shape[:2]) - 96 + 1)
            batch.append(threadedit(im[a : a + 96, b : b + 96], rng))
        logits = model(threadinput([c for c, m in batch]))[:, 0]
        y = torch.from_numpy(np.stack([m[::2, ::2] for c, m in batch]))
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, y, pos_weight=torch.tensor(5.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def response(net, image):
    return net(threadinput([image]))[0, 0].numpy()


def clusters(score, level):
    _, labels = cv.connectedComponents((score > level).astype("B"))
    mass = np.bincount(labels.ravel(), weights=score.ravel())
    mass[0] = 0
    return labels, mass


def expand(z, score, level, limit):
    labels, mass = clusters(score, level)
    seeds = mass[labels] > limit
    _, regions = cv.connectedComponents((z > 0).astype("B"))
    return np.isin(regions, np.unique(regions[seeds & (regions != 0)]))


@dataclass
class Filaments:
    net: nn.Module
    reference: np.ndarray
    peak: float
    strong: float
    local: float

    @classmethod
    def learn(cls, images, valid, seed):
        if not len(images) or not len(valid) or min(images[0].shape[:2]) < 96:
            return None
        return cls.calibrate(threadtrain(images, seed), images, valid)

    @classmethod
    def calibrate(cls, net, images, valid):
        """Keep the supplied network fixed while estimating healthy score limits."""
        if not len(images) or not len(valid):
            raise ValueError("Both healthy splits are required")
        maps = [response(net, im) for im in images]
        ref = cv.dilate(np.max(maps, 0), np.ones((17, 17), "B")).clip(min=-2)
        held = [response(net, im) for im in valid]
        return cls(
            net,
            ref,
            max(float(z.max()) for z in maps + held),
            max(clusters(z, 4)[1].max() for z in maps + held),
            max(clusters(z - ref, 1)[1].max() for z in held),
        )

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "peak", "strong", "local", "complete"), prior)
        if prior.any():
            return result
        z = response(self.net, image)
        strong = expand(z, z, 4, self.strong)
        local = expand(z, z - self.reference, 1, self.local)
        for key, mask in [
            ("peak", expand(z, z, self.peak, 0)),
            ("strong", strong),
            ("local", local),
            ("complete", strong | local),
        ]:
            result[key] = cv.resize(mask.astype("f"), prior.shape[::-1]) > 0.5
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    filaments: Filaments | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        layer = base
        while layer is not None and not isinstance(layer, experts.Inspector):
            layer = getattr(layer, "base", None)
        return cls(
            base,
            Filaments.learn(images, valid, seed) if layer and layer.experts else None,
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.filaments is None
            else self.filaments.options(image, prior)["complete"]
        )
