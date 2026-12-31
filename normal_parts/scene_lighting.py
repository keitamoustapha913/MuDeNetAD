"""Learn which areas provide a stable brightness reference from healthy views."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch


def perturb(im, a):
    return cv.LUT(im, np.clip(np.rint(np.arange(256) * a), 0, 255).astype("B"))


def tiles(im):
    return cv.resize(
        cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f"),
        (24, 24),
        interpolation=cv.INTER_AREA,
    ).ravel()


def weights(train, seed):
    x = torch.from_numpy(np.stack([tiles(im) for im in train]))
    ref = torch.median(x, dim=0).values.clamp(min=1)
    rng = np.random.default_rng(seed)
    gains = rng.uniform(0.6, 1.4, len(train) * 3)
    edited = torch.from_numpy(
        np.stack(
            [tiles(perturb(train[j % len(train)], a)) for j, a in enumerate(gains)]
        )
    )
    targets = torch.tensor(gains, dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        logits = torch.nn.Parameter(torch.zeros_like(ref))
        opt = torch.optim.Adam([logits], lr=0.08)
        for _ in range(500):
            idx = torch.randint(len(edited), (64,))
            y = targets[idx, None]
            z = edited[idx] / ref
            w = logits.softmax(0)
            active = (torch.rand_like(z) > 0.9).float() * w
            pred = (z * active).sum(1) / active.sum(1).clamp_min(1e-8)
            loss = (pred - y[:, 0]).abs().mean() + 0.002 * (
                w * logits.log_softmax(0)
            ).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return ref.numpy(), logits.detach().softmax(0).numpy()


def estimate(im, ref, w):
    ratios = tiles(im) / ref
    ix = np.argsort(ratios)
    return float(ratios[ix[np.searchsorted(np.cumsum(w[ix]), 0.5)]])


@dataclass
class Lighting:
    reference: np.ndarray
    weight: np.ndarray
    limit: float

    @classmethod
    def fit(cls, train, valid, seed, *, uniform=False):
        ref, w = weights(train, seed)
        if uniform:
            w = np.ones_like(w) / len(w)
        limit = max(
            abs(estimate(im, ref, w) - 1) for group in (train, valid) for im in group
        )
        return cls(ref, w, limit * 2)

    @classmethod
    def select(cls, train, valid, seed):
        """Allow for a shift between healthy splits and select on simulated gains."""
        if not len(valid):
            raise ValueError("Need healthy validation images")
        ref, learned = weights(train, seed)
        candidates = []
        adjusted = []
        for w in (learned, np.ones_like(learned) / len(learned)):
            base, held = [
                np.array([estimate(im, ref, w) for im in group])
                for group in (train, valid)
            ]
            limit = 2 * max(abs(base - 1).max(), abs(held - 1).max())
            drift = abs(np.median(base) - np.median(held))
            candidates.append(cls(ref, w, float(limit)))
            adjusted.append(cls(ref, w, float(limit + drift)))
        rng = np.random.default_rng(116)
        errors = np.zeros(len(adjusted))
        for im, a in zip(valid, rng.uniform(0.7, 1.3, len(valid)), strict=True):
            edited = perturb(im, a)
            errors += np.abs([c.correction(edited) - a for c in adjusted])
        index = int(errors.argmin())
        return adjusted[index], candidates, index

    def gain(self, image):
        return estimate(image, self.reference, self.weight)

    def correction(self, image):
        a = self.gain(image)
        if not 0.6 <= a <= 1.4 or abs(a - 1) <= self.limit:
            return 1.0
        # Avoid treating a change to one component as a lighting shift.
        ratios = (tiles(image) / self.reference).reshape(2, 12, 2, 12)
        shifts = np.median(ratios, axis=(1, 3)) - 1
        return a if np.all(shifts * np.sign(a - 1) > self.limit / 2) else 1.0

    def __call__(self, image):
        a = self.correction(image)
        return image if a == 1 else perturb(image, 1 / a)
