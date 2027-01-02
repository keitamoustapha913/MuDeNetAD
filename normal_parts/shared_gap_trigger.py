"""Learn whether local texture indicates an insert among recurring objects."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_loose_patch as base
from .shared_gap import Reference, fields
from .shared_gap_extent import Extent, LearnedGaps, edit, features, probs


def local(signals, ref):
    """Measure each scale at a point and across two surrounding windows."""
    z = signals / ref.limits[:, None, None]
    rows = [z]
    for k in (11, 31):
        rows.append(cv.blur(z.transpose(1, 2, 0), (k, k)).transpose(2, 0, 1))
    return np.concatenate(rows)


def extract(arr, m, rng, n):
    pos = np.flatnonzero(m)
    if not len(pos):
        return None
    ids = rng.choice(pos, n)
    return arr.reshape(len(arr), -1)[:, ids].T


@torch.random.fork_rng(devices=[])
def fit(ref, images, seed):
    rng = np.random.default_rng(seed)
    # Include strong healthy edges among the negatives.
    examples = []
    labels = []
    for im in images:
        signals, gap, _ = fields(im, ref.zone)
        normal = local(signals, ref)
        high = normal[:3].max(0)
        for mask in [high > 0, high > high.max() * 0.65]:
            sample = extract(normal, mask, rng, 256)
            if sample is not None:
                examples.append(sample)
                labels.extend([0] * len(sample))
        for _ in range(2):
            pair = edit(im, gap, ref.radius, rng)
            if pair is None:
                continue
            simulated, truth = pair
            edited_signals, _, _ = fields(simulated, ref.zone)
            altered = local(edited_signals, ref)
            sample = extract(altered, truth & (altered[:3].max(0) > 0), rng, 256)
            if sample is not None:
                examples.append(sample)
                labels.extend([1] * len(sample))
    if not labels or min(labels) == max(labels):
        return None
    torch.manual_seed(seed)
    x = torch.from_numpy(np.concatenate(examples))
    y = torch.tensor(labels, dtype=torch.float32)
    net = nn.Sequential(
        nn.Linear(9, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(500):
        i = torch.randint(len(x), (1024,))
        loss = nn.functional.binary_cross_entropy_with_logits(net(x[i])[:, 0], y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def score(net, ref, f):
    x = local(f, ref)
    m = x[:3].max(0) > 0
    z = np.full(m.shape, -np.inf, "f")
    z[m] = net(torch.from_numpy(x[:, m].T))[:, 0].numpy()
    return z


@dataclass
class Trigger:
    reference: Reference
    net: nn.Module
    limit: float
    margin: float

    @classmethod
    def learn(cls, ref, images, valid, seed):
        net = fit(ref, images, seed)
        if net is None:
            return None
        maxima = np.array(
            [score(net, ref, fields(im, ref.zone)[0]).max() for im in [*images, *valid]]
        )
        maxima = maxima[np.isfinite(maxima)]
        if not len(maxima):
            return None
        return cls(ref, net, float(maxima.max()), float(maxima.std()))

    def masks(self, signals):
        """Compare a peak-only cutoff with one allowing for healthy variation."""
        values = score(self.net, self.reference, signals)
        return values > self.limit, values > self.limit + self.margin


def segment(model, strength, gap, seeds):
    """Reuse the outline network, allowing a warning below every old scale limit."""
    if not seeds.any() or model.net is None or model.cutoff is None:
        return seeds
    locations = strength > 1
    if not locations.any():
        locations = seeds
    area, x = features(strength, gap, model.reference.radius, seed=locations)
    out = np.zeros_like(gap)
    out[area] = probs(model.net, x) > model.cutoff
    return out if out.any() else seeds


@dataclass
class Detector:
    pairs: list[tuple[Extent, Trigger | None]]

    @classmethod
    def learn(cls, images, valid, seed):
        previous = LearnedGaps.learn(images, valid, seed)
        if previous is None:
            return None
        return cls(
            [
                (m, Trigger.learn(m.reference, images, valid, seed))
                for m in previous.models
            ]
        )

    def predict(self, image, prior):
        if prior.any():
            return prior
        out = prior.copy()
        for model, trigger in self.pairs:
            if trigger is None:
                out |= model.options(image)["joint"]
                continue
            ref = model.reference
            signals, gap, _ = fields(image, ref.zone)
            _, seeds = trigger.masks(signals)
            strength = (signals / ref.limits[:, None, None]).max(0)
            out |= segment(model, strength, gap, seeds)
        return out

    def options(self, image, prior):
        out = dict.fromkeys(("prior", "agreement", "peak", "raw", "joint"), prior)
        if prior.any():
            return out
        for model, trigger in self.pairs:
            old = model.options(image)["joint"]
            out["agreement"] = out["agreement"] | old
            if trigger is None:
                peak = raw = prediction = old
            else:
                ref = model.reference
                signals, gap, _ = fields(image, ref.zone)
                peak_seeds, raw = trigger.masks(signals)
                peak = segment(
                    model, (signals / ref.limits[:, None, None]).max(0), gap, peak_seeds
                )
                prediction = segment(
                    model, (signals / ref.limits[:, None, None]).max(0), gap, raw
                )
            out["peak"] = out["peak"] | peak
            out["raw"] = out["raw"] | raw
            out["joint"] = out["joint"] | prediction
        return out


@dataclass
class Inspector:
    base: base.Inspector
    detector: Detector | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            base.Inspector.learn(sources, images, valid, seed),
            Detector.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return prior if self.detector is None else self.detector.predict(image, prior)
