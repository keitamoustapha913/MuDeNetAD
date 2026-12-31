"""Segment local changes in the aligned frame of a recurring component."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from .bridge import Bridge
from .data import load_normals, read
from .logical_scan_check import count
from .pose_shortfall import SEEDS
from .role_vacancy_check import GROUPS
from .site_aligned_support import Registration, contrast, warp


def reduce(tile):
    return (
        cv.resize(
            tile,
            ((tile.shape[1] + 1) // 2, (len(tile) + 1) // 2),
            interpolation=cv.INTER_AREA,
        ).astype("f")
        / 128
        - 1
    )


def features(x, mu, sd):
    return torch.cat([x, mu, sd, ((x - mu) / sd).clamp(-8, 8)], -1).permute(0, 3, 1, 2)


def practice(bank, n=24, size=24):
    tiles, mean, std = bank
    h, w = tiles.shape[1:3]
    x = torch.randint(w - size + 1, (n, 1, 1)) + torch.arange(size)[None, None, :]
    y = torch.randint(h - size + 1, (n, 1, 1)) + torch.arange(size)[None, :, None]
    idx = torch.randint(len(tiles), (n, 1, 1))
    original = tiles[idx, y, x]
    dy, dx = torch.randint(-size, size + 1, (2, n, 1, 1))
    moved = tiles[idx, (y + dy) % h, (x + dx) % w]
    u, v, r, s, t, alpha = torch.rand(6, n, 1, 1)
    a = x - x[:, :, :1] - size * u
    b = y - y[:, :1, :] - size * v
    angle = t * torch.pi
    d = (a * angle.cos() + b * angle.sin()) / (2 + size * r)
    e = (b * angle.cos() - a * angle.sin()) / (2 + size * s)
    mask = (d.square() + e.square() < 1) & (alpha > 0.15)
    changed = original + (moved - original) * (mask * (0.6 + 0.4 * alpha))[..., None]
    target = mask & ((changed - original).abs().amax(-1) > 0.12)
    return features(changed, mean[y, x], std[y, x]), target.float()


def statistics(rows):
    groups = {}
    for row in rows:
        for j, tile, _ in row:
            groups.setdefault(j, []).append(reduce(tile))
    out = {}
    for j, tiles in groups.items():
        if len(tiles) < 10 or min(tiles[0].shape[:2]) < 24:
            continue
        x = torch.from_numpy(np.stack(tiles))
        out[j] = (x, x.mean(0), x.std(0).clamp_min(0.04))
    return out


@torch.random.fork_rng(devices=[])
def fit(groups, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(12, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 8, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(8, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    bank = list(groups.values())
    for i in range(500):
        x, y = practice(bank[i % len(bank)])
        loss = nn.functional.binary_cross_entropy_with_logits(net(x)[:, 0], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def proposals(net, groups, row):
    for j, tile, matrix in row:
        if j not in groups:
            continue
        _, mu, sd = groups[j]
        x = torch.from_numpy(reduce(tile))
        z = net(features(x[None], mu[None], sd[None]))[0, 0].numpy()
        n, labels = cv.connectedComponents((z > 0).astype("B"))
        if n < 2:
            continue
        weights = np.bincount(labels.ravel(), z.clip(0).ravel())
        best = 1 + weights[1:].argmax()
        mask = cv.resize(
            (labels == best).astype("B"),
            tile.shape[1::-1],
            interpolation=cv.INTER_NEAREST,
        )
        yield j, float(weights[best]), mask, matrix


def aligned(bridge, registration, image):
    return list(registration.aligned(bridge.orient(image), bridge))


def project(candidates, limits, shape, axis):
    out = np.zeros(shape[::-1] if axis else shape, "B")
    for j, score, mask, matrix in candidates:
        if score > limits[j]:
            out |= cv.warpAffine(mask, matrix, out.shape[::-1], flags=cv.INTER_NEAREST)
    return (out.T if axis else out) > 0


def refine(image, registration, item):
    j, tile, matrix = item
    ref = registration.references[j]
    observed = contrast(tile, registration.channels)
    try:
        _, a = cv.findTransformECC(
            ref,
            observed,
            np.eye(2, 3, dtype="f"),
            cv.MOTION_AFFINE,
            (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 30, 0.0001),
            None,
            5,
        )
    except cv.error:
        return None
    if not np.isfinite(a).all() or np.linalg.norm(a[:, :2] - np.eye(2)) >= 0.25:
        return None
    transform = matrix @ np.vstack([a, [0, 0, 1]])
    candidate = warp(image, transform, ref.shape)

    def cost(x):
        return np.minimum(abs(x - ref), 0.25).mean()

    if cost(contrast(candidate, registration.channels)) >= cost(observed):
        return None
    return j, candidate, transform


class Inspector:
    @classmethod
    def learn(cls, root):
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        return cls.fit(train, val)

    @classmethod
    def fit(cls, train, val, *, seeds=SEEDS):
        b = Bridge.learn(train, val, 42)
        if b is None:
            return {}
        reg = Registration.learn(train, b)
        if reg is None:
            return {}
        rows = [aligned(b, reg, im) for ims in (train, val) for im in ims]
        groups = statistics(rows[: len(train)])
        if not groups:
            return {}
        models = {}
        for seed in seeds:
            m = cls()
            m.bridge, m.registration, m.groups = b, reg, groups
            m.net = fit(groups, seed)
            m.limits = {int(j): 0.0 for j in groups}
            for row in rows:
                for j, score, _, _ in proposals(m.net, groups, row):
                    m.limits[j] = max(score, m.limits[j])
            models[seed] = m
        return models

    def predict(self, image, prior):
        if prior.any():
            return prior
        row = aligned(self.bridge, self.registration, image)
        accepted = []
        for item in row:
            for candidate in proposals(self.net, self.groups, [item]):
                j, score, _, _ = candidate
                if score <= self.limits[j]:
                    continue
                other = refine(self.bridge.orient(image), self.registration, item)
                if other is not None:
                    for alt in proposals(self.net, self.groups, [other]):
                        if alt[1] > self.limits[j]:
                            candidate = alt
                accepted.append(candidate)
        return project(accepted, self.limits, image.shape[:2], self.bridge.axis)


def record(root):
    models = Inspector.learn(root)
    if not models:
        return None
    data = {str(s): [m.limits, {}] for s, m in models.items()}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            empty = np.zeros(image.shape[:2], bool)
            for s, m in models.items():
                mask = m.predict(image, empty)
                if mask.any():
                    truth = (
                        empty
                        if group == "good"
                        else load_mask(root, group, path, empty.shape)
                    )
                    data[str(s)][1][group + "/" + path.stem] = count(mask, truth)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: record(r) for r in parser.parse_args().roots}, allow_nan=False
        )
    )
