"""Represent fine surface texture before reducing spatial resolution."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import shared_blends as blends


def features(im):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    a = cv.resize(im, (160, 128), interpolation=cv.INTER_AREA).astype("f")
    h = cv.cvtColor(a / 255, cv.COLOR_BGR2HSV)
    vals = [a, h[:, :, 1], a[:, :, 2] - a[:, :, 1], a[:, :, 1] - a[:, :, 0]]
    for r in [1, 3, 7]:
        d = g - cv.GaussianBlur(g, (0, 0), r)
        vals.append(cv.resize(np.abs(d), (160, 128), interpolation=cv.INTER_AREA))
    b = np.dstack(vals)
    return np.dstack([cv.blur(b, (k, k)) for k in (3, 9)]).reshape(-1, 18)


def bank(images):
    return torch.from_numpy(np.stack([features(im) for im in images]))


def embed(x, ms, scale=0.35):
    out = []
    gen = torch.Generator().manual_seed(0)
    proj = torch.randn(x.shape[-1], 128, generator=gen) * scale
    for m in ms:
        vals = []
        for chunk in x.split(16):
            f = chunk[:, m.flatten()] @ proj
            vals.append(torch.cat([f.sin().mean(1), f.cos().mean(1)], 1))
        out.append(torch.cat(vals))
    return torch.stack(out)


@dataclass
class Grain:
    model: blends.Blends
    mean: torch.Tensor
    scale: torch.Tensor
    reference: torch.Tensor
    limit: torch.Tensor

    @classmethod
    def learn(cls, model, images, valid):
        if model is None:
            return None
        x = bank(images)
        mean = x.mean((0, 1))
        scale = x.std((0, 1)).clamp_min(1e-5)
        ref = embed((x - mean) / scale, model.masks)
        checks = embed((bank(valid) - mean) / scale, model.masks)
        limit = blends.distances(checks, ref).amax(1).clamp_min(1e-5)
        return cls(model, mean, scale, ref, limit)

    def scores(self, image):
        query = embed((bank([image]) - self.mean) / self.scale, self.model.masks)
        return (blends.distances(query, self.reference)[:, 0] / self.limit).numpy()


@torch.random.fork_rng(devices=[])
def learnsite(x, ms, seed):
    target = np.zeros(ms[0].shape, "i")
    for j, m in enumerate(ms):
        target[m] = j + 1
    if target.all():
        return None
    idx = [torch.tensor(np.where(target.flatten() == i)[0]) for i in range(len(ms) + 1)]
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(x.shape[-1], 48),
        torch.nn.SiLU(),
        torch.nn.Linear(48, 32),
        torch.nn.SiLU(),
        torch.nn.Linear(32, len(idx)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    labels = torch.arange(len(idx)).repeat_interleave(128)
    for _ in range(400):
        loc = torch.cat([a[torch.randint(len(a), (128,))] for a in idx])
        p = net(x[torch.randint(len(x), (len(loc),)), loc])
        loss = torch.nn.functional.cross_entropy(p, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def frequencies(z, masks):
    return np.stack([z[m].mean(0) for m in masks])


def histogram(a, centers):
    labels = torch.cat([torch.cdist(v, centers).argmin(2) for v in a.split(16)])
    return torch.stack(
        [torch.bincount(v, minlength=len(centers)) for v in labels]
    ).float()


def vocabulary(a, k, seed):
    gen = torch.Generator().manual_seed(seed)
    b = a.flatten(0, 1)
    b = b[torch.randperm(len(b), generator=gen)[:16000]]
    c = b[:k]
    for _ in range(20):
        d = torch.cdist(b, c).argmin(1)
        c = torch.stack(
            [
                b[d == j].mean(0) if (d == j).any() else center
                for j, center in enumerate(c)
            ]
        )
    return c


def ranges(train, valid, mask):
    a = train[:, mask.flatten()]
    b = valid[:, mask.flatten()]
    result = []
    for seed in (0, 1):
        for k in (8, 12, 16, 24):
            c = vocabulary(a, k, seed)
            low = histogram(torch.cat([a, b]), c).amin(0)
            result.append((c, low))
    return result


def shortfall(query, mask, models):
    a = query[:, mask.flatten()]
    return np.mean(
        [
            float(((low - histogram(a, c)) / (low + 5)).clamp_min(0).max())
            for c, low in models
        ]
    )


def regpredict(ms, active, z, f, avg, refine=True):
    ext = [cv.dilate(m.astype("B"), np.ones((11, 11), "B")) > 0 for m in ms]
    mask = np.zeros(ms[0].shape, bool)
    for i in np.where(active)[0]:
        out = ext[i]
        if not refine:
            mask |= out
            continue
        for j in range(len(ms)):
            if j == i:
                continue
            if (
                f[i, j + 1] > 0.3
                and f[j, i + 1] > avg[j, i + 1] * 0.7
                and f[i, j + 1] + f[j, i + 1] > 0.65
                and f[i, 0] < 0.12
            ):
                out = out | ext[j]
            elif (
                f[i, j + 1] > 0.3
                and f[i, j + 1] < 0.55
                and f[j, i + 1] < avg[j, i + 1] * 0.8
                and f[i, 0] < 0.16
            ):
                out = ext[i] & (cv.blur(z[:, :, j + 1], (7, 7)) > 0.32)
        if f[i, 0] > 0.15 and f[i, i + 1] > 0.3:
            bg = cv.blur(z[:, :, 0], (7, 7)) > 0.4
            if cv.distanceTransform((bg & ext[i]).astype("B"), 2, 5).max() > 7:
                out = ext[i] & (cv.blur(z[:, :, 0], (7, 7)) > 0.2)
        mask |= out
    return mask


@dataclass
class Ingredients:
    grain: Grain
    net: torch.nn.Module
    avg: np.ndarray
    groups: list

    @classmethod
    def learn(cls, model, images, valid, seed):
        grain = Grain.learn(model, images, valid)
        if grain is None:
            return None
        x = (bank(images) - grain.mean) / grain.scale
        net = learnsite(x, model.masks, seed)
        if net is None:
            return None
        with torch.no_grad():
            avg = np.mean(
                [
                    frequencies(
                        net(a).softmax(-1).numpy().reshape(128, 160, -1), model.masks
                    )
                    for a in x
                ],
                axis=0,
            )
        a = (blends.bank(images) - model.mean) / model.scale
        b = (blends.bank(valid) - model.mean) / model.scale
        groups = [ranges(a, b, m) for m in model.masks]
        return cls(grain, net, avg, groups)

    @torch.no_grad()
    def options(self, image):
        model = self.grain.model
        scores = self.grain.scores(image)
        active = scores > 1.25
        full = active.copy()
        if not active.any() and scores.max() > 1:
            q = (blends.bank([image]) - model.mean) / model.scale
            for i in np.flatnonzero(scores > 1):
                full[i] = shortfall(q, model.masks[i], self.groups[i]) > 0.4
        if not full.any():
            return {
                name: np.zeros(image.shape[:2], bool)
                for name in ("texture", "relations", "inventory")
            }
        x = (bank([image])[0] - self.grain.mean) / self.grain.scale
        z = self.net(x).softmax(-1).numpy().reshape(128, 160, -1)
        f = frequencies(z, model.masks)
        result = {}
        for name, flags in [
            ("texture", active),
            ("relations", active),
            ("inventory", full),
        ]:
            mask = regpredict(model.masks, flags, z, f, self.avg, name != "texture")
            result[name] = (
                cv.resize(
                    mask.astype("B"), image.shape[1::-1], interpolation=cv.INTER_NEAREST
                )
                > 0
            )
        return result

    def predict(self, image):
        return self.options(image)["inventory"]


@dataclass
class Inspector:
    base: blends.Inspector
    ingredients: Ingredients | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = blends.Inspector.learn(sources, images, valid, seed)
        return cls(base, Ingredients.learn(base.blends, images, valid, seed))

    def predict(self, image):
        if self.ingredients is None:
            return self.base.predict(image)
        mask = self.ingredients.predict(image)
        return mask if mask.any() else self.base.base.predict(image)
