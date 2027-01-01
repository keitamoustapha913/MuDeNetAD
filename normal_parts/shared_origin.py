"""Predict which healthy region a patch belongs to and localize unusual clusters."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .patch_origin import inputs
from .shared_presence import Mixture


@torch.random.fork_rng(devices=[])
def fit(x, labels, seed, shuffle=False):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 48),
        nn.SiLU(),
        nn.Linear(48, 32),
        nn.SiLU(),
        nn.Linear(32, int(labels.max()) + 1),
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.005)
    data = torch.from_numpy(x).flatten(1, 2)
    y = torch.from_numpy(labels).flatten()
    if shuffle:
        y = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(seed + 1))]
    for _ in range(800):
        i = torch.randint(len(data), (1024,))
        j = torch.randint(len(y), (1024,))
        loss = nn.functional.cross_entropy(net(data[i, j]), y[j])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval()


class Origin:
    def __init__(self, base, train, valid, seed, shuffle=False):
        self.base = base
        self.labels = np.zeros(base.base.groups["learned"][0].mask.shape, np.int64)
        for i, r in enumerate(base.base.groups["learned"], 1):
            self.labels[r.mask] = i
        bank = np.stack([inputs(im) for im in train[::3]])
        self.center = bank.mean((0, 1, 2))
        self.spread = bank.std((0, 1, 2)).clip(0.01)
        self.net = fit((bank - self.center) / self.spread, self.labels, seed, shuffle)
        self.regions = [self.labels == i for i in range(1, int(self.labels.max()) + 1)]
        ref = np.stack([self.errors(im) for im in valid])
        self.mean = ref[::2].mean(0)
        self.scale = ref[::2].std(0).clip(0.05)
        limits = np.stack([self.measure(v)[0] for v in ref[1::2]])
        self.high = limits.max(0)

    @classmethod
    def learn(cls, train, valid, seed):
        base = Mixture.learn(train, valid, seed)
        return cls(base, train, valid, seed) if base is not None else None

    @torch.no_grad()
    def errors(self, image):
        x = torch.from_numpy((inputs(image) - self.center) / self.spread)
        p = self.net(x).softmax(-1).numpy()
        return 1 - np.take_along_axis(p, self.labels[..., None], axis=-1)[..., 0]

    def measure(self, error):
        local = cv.blur((error - self.mean) / self.scale, (5, 5))
        stats = np.stack(
            [
                [local[m].max(), local[m].mean(), (error[m] > 0.5).mean()]
                for m in self.regions
            ]
        )
        return stats, local

    def options(self, image):
        error = self.errors(image)
        stats, local = self.measure(error)
        out = {}

        def add(key, mask):
            if mask.any():
                out.setdefault(key, np.zeros_like(mask))[:] |= mask

        for m, (peak, avg, frac), (h, a, f) in zip(
            self.regions, stats, self.high, strict=True
        ):
            if avg > a:
                add("mean", m)
            if frac > f:
                add("area", m)
            if peak > h:
                add("whole", m)
                for k, low in (("relative", peak * 0.3), ("fixed", 2.0)):
                    _, cc = cv.connectedComponents(np.uint8(m & (local > low)))
                    ids = np.unique(cc[m & (local > h)])
                    add(k, np.isin(cc, ids[ids > 0]))
                add("alien", m & (error > 0.5))
        return {
            k: cv.resize(
                v.astype("B"), image.shape[1::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
            for k, v in out.items()
        }


class Review:
    @classmethod
    def learn(cls, train, valid, seed):
        origin = Origin.learn(train, valid, seed)
        return (
            cls(origin, train, valid, seed, counts=False)
            if origin is not None
            else None
        )

    def predict(self, image):
        options = self.origin.options(image)
        options["base"] = self.origin.base.predict(image)
        return self.reviews(image, options)["hue"]

    def __init__(self, origin, train, valid, seed, *, counts=True):
        from .area_landmarks import learn_landmarks
        from .landmark_inventory import LandmarkInventory
        from .site_material_presence import hue, reference

        self.origin = origin
        x, v = [np.stack([hue(im) for im in group]) for group in (train, valid)]
        self.hues = [reference(x, v, m) for m in origin.regions]
        self.masks = origin.base.masks(train.shape[1:3])
        self.region = None
        if not counts:
            return
        model = learn_landmarks(train, seed, refine=True)
        self.inventory = (
            LandmarkInventory.learn(model, train) if model is not None else None
        )
        if self.inventory is not None:
            x, y = np.rint(self.inventory.centers).astype(int).T
            for i, m in enumerate(self.masks):
                if m[y, x].all():
                    self.region = i
                    self.limits = np.array([self.count(im) for im in valid])
                    break

    def count(self, image):
        _, s = self.inventory.model.locate(image)
        return int((s >= self.inventory.threshold).sum())

    def reviews(self, image, proposals):
        from .site_material_presence import hue, missing

        prior = proposals.get("base", np.zeros(image.shape[:2], bool))
        local = proposals.get("fixed", prior)
        trim = local if local.sum() < prior.sum() else prior
        core = self.origin.base.evidence(image)[0]
        safe = trim if max(core) > 1 else prior
        h = hue(image)
        shortage = np.zeros_like(prior)
        for mask, m, ref in zip(
            self.masks, self.origin.regions, self.hues, strict=True
        ):
            if missing(h[m], *ref):
                shortage |= mask
        revised = safe if safe.any() else shortage
        out = {"safe": safe, "hue": revised}
        if self.region is not None:
            count = self.count(image)
            for k, alarm in (
                ("range", count < self.limits.min() or count > self.limits.max()),
                ("typical", count != self.inventory.model.count),
            ):
                out[k] = self.masks[self.region] if alarm else revised
                out[k + "_fill"] = (
                    self.masks[self.region] if alarm and not revised.any() else revised
                )
        return out
