"""Recognize distributed mixing of two discovered materials from simulated exchanges."""

from dataclasses import dataclass
from itertools import combinations

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .patch_origin import cluster, inputs


def tiles(mask, seed):
    cv.setRNGSeed(seed)
    ids, _ = cluster(np.column_stack(np.where(mask)).astype("f"), 6)
    points = np.flatnonzero(mask)
    return [points[ids.ravel() == i] for i in range(6)]


def describe(v):
    # Each side lists the fraction that looks native and the fraction
    # that looks like its partner, measured in six spatial groups.
    return np.sort(v, axis=-2).reshape(len(v), -1)


def synthesize(data, seed):
    rng = np.random.default_rng(seed)
    x = data[rng.integers(len(data), size=8192)].copy()
    y = np.zeros(len(x), dtype=np.float32)
    fraction = rng.uniform(0.15, 0.85, (len(x), 2, 1, 1))
    fraction[:, 1] = 1 - fraction[:, 0]
    fraction = np.clip(fraction + rng.normal(0, 0.09, (len(x), 2, 6, 1)), 0, 1)
    y[:4096] = 1
    fraction[4096:5120, 0] = 0
    fraction[5120:6144, 1] = 0
    fraction[6144:7168, :, 2:] = 0
    fraction[7168:] = 0
    other = x[:, ::-1, :, ::-1]
    return describe(x * (1 - fraction) + other * fraction).astype("f"), y


def fit(data, seed):
    a, b = synthesize(data, seed)
    x, y = torch.from_numpy(a), torch.from_numpy(b)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.SiLU(), nn.Linear(32, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(400):
            idx = torch.randint(len(x), (128,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x[idx])[:, 0], y[idx]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@dataclass
class MaterialExchange:
    origin: object
    groups: list
    pairs: list
    net: object = None
    limits: np.ndarray | None = None
    partial: nn.Module | None = None
    typical: np.ndarray | None = None

    @torch.no_grad()
    def observe(self, image):
        o = self.origin
        values = torch.from_numpy((inputs(image) - o.center) / o.scale)
        scores = np.sqrt(o.net(values).softmax(-1).numpy()) @ o.codes.T
        predicted = scores.argmax(-1)
        memberships = np.eye(len(o.codes), dtype="f")[predicted.ravel()]
        stats = np.stack(
            [[memberships[g].mean(0) for g in groups] for groups in self.groups]
        )
        data = np.stack(
            [[stats[i][:, [i, j]], stats[j][:, [j, i]]] for i, j in self.pairs]
        )
        return data, predicted

    @classmethod
    def learn(cls, origin, train, val, seed):
        pairs = list(combinations(range(len(origin.codes)), 2))
        if not pairs or min(np.bincount(origin.labels.ravel())) < 6:
            return None
        obj = cls(
            origin,
            [tiles(origin.labels == j, seed) for j in range(len(origin.codes))],
            pairs,
        )
        data = np.concatenate([obj.observe(im)[0] for im in train[::4]])
        obj.net = fit(data, seed)
        obj.partial = fit_partial(data, seed)
        held = np.stack([obj.observe(im)[0] for im in val])
        obj.limits = np.max([obj.scores(v) for v in held], 0)
        obj.typical = calibrate(obj.partial, held, seed)
        return obj

    @torch.no_grad()
    def scores(self, data):
        neural = self.net(torch.from_numpy(describe(data)))[:, 0].numpy()
        reciprocal = data[:, :, :, 1].mean(2).min(1)
        partial = self.partial(torch.from_numpy(data.mean(2).reshape(len(data), 4)))[
            :, 0
        ].numpy()
        return np.stack((neural, reciprocal, partial), 1)

    def candidates(self, image):
        data, pred = self.observe(image)
        scores = self.scores(data)
        out = {}
        for i, pair in enumerate(self.pairs):
            source = np.isin(self.origin.labels, pair)
            seen = np.isin(pred, pair)
            masks = {"whole": source, "visible": source & seen, "union": source | seen}
            out[pair] = (
                scores[i],
                [*self.limits[i], self.typical[i]],
                data[i].mean(1),
                {
                    k: cv.resize(
                        np.uint8(m), image.shape[1::-1], interpolation=cv.INTER_NEAREST
                    )
                    > 0
                    for k, m in masks.items()
                },
            )
        return out


def select(scores, limits, method):
    net, reciprocal, partial = scores
    if method == "calibrated":
        return reciprocal > limits[1] and partial > max(
            limits[2], (limits[2] + limits[3]) / 2
        )
    if method == "partial":
        return partial > max(0, limits[2])
    if method == "bidirectional":
        return partial > max(0, limits[2]) and reciprocal > limits[1]
    neural = net > max(0, limits[0])
    simple = reciprocal > limits[1]
    if method == "neural":
        return neural
    if method == "reciprocal":
        return simple
    if method == "agreement":
        return neural and simple
    raise ValueError("Unknown exchange rule")


def choose(candidates, method):
    eligible = [
        (
            score[
                2
                if method in ("partial", "bidirectional", "calibrated")
                else 1
                if method == "reciprocal"
                else 0
            ],
            pair,
        )
        for pair, (score, limits, _, _) in candidates.items()
        if select(score, limits, method)
    ]
    return max(eligible)[1] if eligible else None


def simulate_partial(data, seed):
    """Include displaced, fully exchanged and unrelated content as negatives."""
    rng = np.random.default_rng(seed)
    n = 16384
    x = data[rng.integers(len(data), size=n)].mean(2)
    fraction = rng.uniform(0.04, 0.8, (n, 2, 1))
    # Positive pairs retain some of each native material. One direction
    # can be much more strongly represented than the other.
    fraction[: n // 2, 0] = rng.uniform(0.35, 0.8, (n // 2, 1))
    fraction[n // 2 : 5 * n // 8] = 0
    fraction[5 * n // 8 : 6 * n // 8, 0] = 0
    fraction[6 * n // 8 : 7 * n // 8, 0] = 1
    values = x * (1 - fraction) + x[:, ::-1, ::-1] * fraction
    values[7 * n // 8 :, 0] *= rng.uniform(0, 0.65, (n // 8, 1))
    values[::2] = values[::2, ::-1].copy()
    return values.astype("f").reshape(n, 4), (np.arange(n) < n // 2).astype("f")


def fit_partial(data, seed):
    a, b = simulate_partial(data, seed)
    x, y = torch.from_numpy(a), torch.from_numpy(b)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(750):
            idx = torch.randint(len(x), (128,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x[idx])[:, 0], y[idx]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def calibrate(net, held, seed):
    """Typical response to mixtures simulated from held normal regions."""
    values = []
    for pair in held.transpose(1, 0, 2, 3, 4):
        x, y = simulate_partial(pair, seed + 1)
        values.append(float(net(torch.from_numpy(x[y > 0])).median()))
    return np.array(values)


@dataclass
class ExchangeDetector:
    """Use a learned material partition when the inventory model supports one."""

    prior: object
    exchange: MaterialExchange | None

    @classmethod
    def learn(cls, train, val, seed, *, joint=None):
        from .separate_body import BodyAwareComposition

        prior = BodyAwareComposition.learn(train, val, seed, joint=joint)
        composition = prior.joint.composition
        if composition.route != "material":
            return cls(prior, None)
        return cls(
            prior, MaterialExchange.learn(composition.model.origin, train, val, seed)
        )

    def predict(self, image, *, method="calibrated", extent="union", guard=False):
        if self.exchange is not None:
            options = self.exchange.candidates(image)
            pair = choose(options, method)
            if pair is not None:
                return options[pair][3][extent]
            if guard:
                from .material_guard import guarded_fallback

                return guarded_fallback(self.prior.joint, image)
        return self.prior.predict(image)
