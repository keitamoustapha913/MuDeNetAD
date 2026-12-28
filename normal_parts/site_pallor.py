"""Model color loss inside independently moving frames."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .mode_tracks import locate
from .site_inset import aligned, put


def registered(blend, image):
    view, shift, _ = aligned(image, blend.imprint.inner.obj)
    for part, (mask, pad) in blend.frames:
        bank = blend.imprint.bank[0] if part is blend.imprint.inner.part else [part.ref]
        x, y, q = max(
            (locate(view, ref, part.box) for ref in bank), key=lambda row: row[2]
        )
        x, y = int(x) - pad - int(shift[0]), int(y) - pad - int(shift[1])
        h, w = mask.shape
        if (
            x < 0
            or y < 0
            or x + w > image.shape[1]
            or y + h > image.shape[0]
            or q < part.low
        ):
            yield None
        else:
            yield image[y : y + h, x : x + w], (x, y)


def features(patch):
    color = cv.blur(patch.astype("f"), (3, 3)) / 255
    bright = color.max(2)
    spread = bright - color.min(2)
    local = cv.blur(np.dstack((spread, bright)), (17, 17))
    return np.dstack((local, bright)), spread


def learners(x, y, seed, *, deep=False, steps=600):
    linear = np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)[0]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        nn = torch.nn
        layers = [nn.Linear(3, 24), nn.SiLU()]
        if deep:
            layers.extend([nn.Linear(24, 16), nn.SiLU()])
        net = nn.Sequential(*layers, nn.Linear(16 if deep else 24, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        a, b = torch.Tensor(x), torch.Tensor(y)
        for _ in range(steps):
            i = torch.randint(len(x), (1024,))
            loss = (net(a[i])[:, 0] - b[i]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return linear, net.eval()


@dataclass
class Profile:
    mask: np.ndarray
    linear: np.ndarray
    net: torch.nn.Module
    limits: np.ndarray
    baseline: np.ndarray
    bank: np.ndarray

    @torch.no_grad()
    def maps(self, patch):
        x, y = features(patch)
        brightness = x[..., 2]
        if hasattr(self.net, "inputs"):
            x = self.net.inputs(x)
        linear = x @ self.linear[:3].astype("f") + self.linear[3].astype("f")
        predicted = self.net(torch.from_numpy(x))[..., 0].numpy()
        return (np.stack([x[..., 0], linear, predicted]) - y) * brightness * self.mask

    @classmethod
    def learn(cls, mask, train, val, seed, *, shared=None):
        if not mask.any() or not len(train) or not len(val):
            return None
        if shared is None:
            rng = np.random.default_rng(seed)
            rows = []
            for patch in train:
                x, y = features(patch)
                ids = rng.integers(mask.sum(), size=256)
                rows.append(np.column_stack([x[mask][ids], y[mask][ids]]))
            data = np.vstack(rows)
            shared = learners(data[:, :3], data[:, 3], seed)
        model = cls(
            mask,
            *shared,
            np.zeros(3),
            np.zeros(3),
            np.stack(train),
        )
        scores = np.stack([model.maps(patch) for patch in (*train, *val)])
        healthy = scores[: len(train)]
        model.baseline = healthy.mean(0) + 2 * healthy.std(0)
        scores -= model.baseline
        model.limits = scores.max((0, 2, 3))
        return model

    def seeds(self, patch):
        direct, linear, neural = (
            self.maps(patch) - self.baseline > self.limits[:, None, None]
        )
        return direct, linear, neural, direct & linear, direct & neural

    def distance(self, patch):
        # Select by the whole frame, then tolerate small alignment differences
        # by using the nearest of those examples at each pixel.
        errors = np.array(
            [cv.absdiff(ref, patch)[self.mask].mean() for ref in self.bank]
        )
        nearest = self.bank[np.argsort(errors)[:10]].astype("f")
        return np.linalg.norm(nearest - patch, axis=-1).min(0)


def outline(distance, seed, mask):
    active = mask & (distance > np.median(distance[seed]) * 0.25)
    _, labels = cv.connectedComponents(active.astype("B"))
    return active & np.isin(labels, np.unique(labels[seed]))


@dataclass
class Pallor:
    blend: object
    profiles: list
    names = (
        "pallor_local",
        "pallor_linear",
        "pallor_neural",
        "pallor_joint_linear",
        "pallor_joint_neural",
    )

    @classmethod
    def learn(cls, blend, train, val, seed, *, shared=None):
        if blend is None or not len(train) or not len(val):
            return None
        rows = [list(registered(blend, im)) for im in (*train, *val)]
        profiles = []
        for (_, (mask, _)), samples in zip(blend.frames, zip(*rows), strict=True):
            tr = [item[0] for item in samples[: len(train)] if item is not None]
            vl = [item[0] for item in samples[len(train) :] if item is not None]
            profiles.append(Profile.learn(mask, tr, vl, seed, shared=shared))
        return cls(blend, profiles)

    def options(self, image, prior):
        if prior.any():
            return [prior] * len(self.names)
        results = [np.zeros_like(prior) for _ in self.names]
        for profile, item in zip(
            self.profiles, registered(self.blend, image), strict=True
        ):
            if profile is None or item is None:
                continue
            patch, xy = item
            seeds = profile.seeds(patch)
            if not any(m.any() for m in seeds):
                continue
            distance = profile.distance(patch)
            for m, seed in zip(results, seeds, strict=True):
                if seed.any():
                    m |= put(m.shape, outline(distance, seed, profile.mask), *xy)
        return results
