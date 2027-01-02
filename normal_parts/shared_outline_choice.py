"""Learn the expected Dice gain from switching to a finer outline."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_loose_patch import occlude
from .shared_surface_retry import Check, Previous


def dice(a, b):
    return (
        2 * np.count_nonzero(a & b) / max(1, np.count_nonzero(a) + np.count_nonzero(b))
    )


def boundary(image, mask):
    """Mean color jump across the outline at two distances."""
    rows = []
    for im, m in ((image, mask), (image.transpose(1, 0, 2), mask.T)):
        y, x = np.where(m[1:] != m[:-1])
        for d in (1, 3):
            u = im[np.minimum(y + d, len(im) - 1), x].astype("f")
            v = im[np.maximum(y + 1 - d, 0), x].astype("f")
            rows.append(np.abs(u - v).mean(1))
    return np.array(
        [
            float(np.concatenate(rows[n::2]).mean())
            if len(rows[n]) + len(rows[n + 2])
            else 0
            for n in range(2)
        ]
    )


def features(image, prior, fine):
    proposal = fine["joint"]
    contrast = np.log((1 + boundary(image, proposal)) / (1 + boundary(image, prior)))
    return np.array(
        [
            dice(fine["statistical"], fine["neural"]),
            np.log1p(np.count_nonzero(prior)),
            np.log1p(np.count_nonzero(proposal)),
            *contrast,
        ]
    )


def samples(loose, valid, seed):
    """Generate local occlusions and large material changes on healthy images."""
    rng = np.random.default_rng(seed)
    for i, image in enumerate(valid):
        for mat in loose.materials:
            y, x = np.where(mat.mask)
            if not len(y) or min(mat.mask.shape) < 80:
                continue
            for large in (False, False, True):
                im = image.copy()
                truth = np.zeros(image.shape[:2], bool)
                crop = im[loose.area]
                target = truth[loose.area]
                if large:
                    crop[mat.mask] = np.roll(crop, len(mat.mask) // 2, axis=0)[mat.mask]
                    target[:] = mat.mask
                else:
                    idx = rng.integers(len(y))
                    a = np.clip(y[idx] - 40, 0, len(mat.mask) - 80)
                    b = np.clip(x[idx] - 40, 0, mat.mask.shape[1] - 80)
                    sl = np.s_[a : a + 80, b : b + 80]
                    crop[sl], target[sl] = occlude(crop[sl], None, rng)
                fine = loose.options(im, np.zeros_like(truth))
                proposal = fine["joint"]
                if not proposal.any():
                    continue
                for step in (4, 8, 16):
                    reduced = cv.resize(
                        truth.astype("f"),
                        None,
                        fx=1 / step,
                        fy=1 / step,
                        interpolation=cv.INTER_AREA,
                    )
                    tiles = reduced > rng.uniform(0, 0.65)
                    prior = (
                        cv.resize(
                            tiles.astype("B"),
                            truth.shape[::-1],
                            interpolation=cv.INTER_NEAREST,
                        )
                        > 0
                    )
                    if prior.any():
                        yield (
                            i,
                            features(im, prior, fine),
                            dice(proposal, truth) - dice(prior, truth),
                        )


@dataclass
class Gain:
    mean: np.ndarray
    scale: np.ndarray
    net: nn.Module
    linear: np.ndarray

    @classmethod
    @torch.random.fork_rng(devices=[])
    def fit(cls, x, y, seed):
        torch.manual_seed(seed)
        mean = x.mean(0)
        scale = x.std(0).clip(0.01)
        inputs = torch.tensor((x - mean) / scale, dtype=torch.float)
        target = torch.tensor(y[:, None], dtype=torch.float)
        net = nn.Sequential(nn.Linear(x.shape[1], 24), nn.SiLU(), nn.Linear(24, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(250):
            loss = (net(inputs) - target).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        linear = np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)[0]
        return cls(mean, scale, net.eval(), linear)

    @torch.no_grad()
    def predict(self, x):
        z = torch.tensor((x - self.mean) / self.scale, dtype=torch.float)
        return x @ self.linear[:-1] + self.linear[-1], self.net(z).numpy()[..., 0]


@dataclass
class Choice:
    check: Check
    gain: Gain | None

    @classmethod
    def learn(cls, check, valid, seed, *, audit=None):
        rows = list(samples(check.loose, valid, seed))
        if not rows:
            return cls(check, None)
        indices, x, y = map(np.asarray, zip(*rows, strict=True))
        if audit is not None:
            audit(indices, x, y, seed)
        return cls(check, Gain.fit(x, y, seed))

    def options(self, image, prior):
        if not prior.any():
            original = self.check.options(image, prior)["joint"]
            return {
                "prior": prior,
                "fixed": original,
                "linear": original,
                "joint": original,
            }
        fine = self.check.loose.options(image, np.zeros_like(prior))
        proposal = fine["joint"]
        fixed = self.check.select(prior, fine)
        linear = joint = prior
        if self.gain is None:
            linear = joint = fixed
        elif (proposal & prior).any() and not np.array_equal(proposal, prior):
            a, b = self.gain.predict(features(image, prior, fine))
            if a > 0:
                linear = proposal
            if b > 0:
                joint = proposal
        return {"prior": prior, "fixed": fixed, "linear": linear, "joint": joint}


@dataclass
class Inspector:
    base: Previous
    choice: Choice | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = Previous.learn(sources, images, valid, seed)
        check = Check.reuse(base)
        return cls(base, Choice.learn(check, valid, seed) if check else None)

    def predict(self, image):
        prior = self.base.predict(image)
        return self.choice.options(image, prior)["joint"] if self.choice else prior
