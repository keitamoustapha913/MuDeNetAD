"""Measure independent part lengths from learned landmarks and local texture."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_patch_survival as survival

anchor = survival.joint.anchor


def dimensions(scan, shape):
    modes, patterns, frames, _, _ = scan
    scale = np.array(shape[::-1]) / np.array(frames.shape[1:][::-1])
    ends = (
        np.array(
            [
                size / 2 + abs(p.mean(0).argmax() - p.shape[1] // 2)
                for (size, _), p in zip(modes, patterns, strict=True)
            ]
        )
        * scale.mean()
    )
    return scale, ends, round(len(patterns[0]) * scale.mean() / 4)


def grid(ends, radius):
    theta = np.arange(144) * np.pi / 72
    u = np.stack([np.cos(theta), np.sin(theta)], -1).astype("f")
    v = np.stack([-u[:, 1], u[:, 0]], -1)
    along = np.linspace(radius * 1.3, ends.min() * 0.7, 24)
    across = np.linspace(-radius * 1.5, radius * 1.5, 9)
    points = (
        along[None, None, :, None] * u[:, None, None, :]
        + across[None, :, None, None] * v[:, None, None, :]
    )
    return points.reshape(-1, len(along), 2).astype("f"), u, v


def sample(gray, point, bank, ends, radius):
    coords, u, v = bank
    values = (
        cv.remap(gray, coords + point, None, cv.INTER_LINEAR)
        .reshape(len(u), 9, -1)
        .astype("f")
    )
    contrast = (
        values[:, 2:7].mean(1) - (values[:, :2].mean(1) + values[:, -2:].mean(1)) / 2
    )
    scores = contrast.clip(-50, 120).mean(-1)
    j = scores.argmax()
    steps = np.arange(round(ends.max() + 3 * radius), dtype="f")
    offset = np.arange(-2 * radius, 2 * radius, dtype="f")
    coords = point + steps[None, :, None] * u[j] + offset[:, None, None] * v[j]
    patch = cv.remap(gray, coords, None, cv.INTER_LINEAR).astype("f")
    texture = np.abs(patch - cv.GaussianBlur(patch, (0, 0), 1.2))
    features = np.concatenate(
        [x.reshape(4, radius, -1).mean(1) for x in (patch / 128, texture / 16)]
    )
    return u[j], scores[j], features


def observe(images, scan, nt, seed):
    scale, ends, radius = dimensions(scan, images[0].shape[:2])
    peaks = anchor.detect(scan, nt, seed)
    bank = grid(ends, radius)
    positions = ((peaks[:, :2, 1:] + 0.5) * scale - 0.5).astype("f")
    rows = []
    for im, points in zip(images, positions, strict=True):
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        rows.extend(sample(gray, p, bank, ends, radius) for p in points)
    direction, contrast, features = map(np.stack, zip(*rows, strict=True))
    return (
        ends,
        radius,
        positions,
        direction.reshape(-1, 2, 2),
        peaks[:, :2, 0],
        contrast.reshape(-1, 2),
        features.reshape(len(images), 2, *features.shape[1:]),
    )


def direct(features, ends, radius):
    center = features[:, :, 1:3].mean(2)
    smooth = np.stack([cv.blur(row, (9, 1)) for row in center])
    distance = round(radius * 0.8)
    drop = smooth[:, :, :-distance] - smooth[:, :, distance:]
    start = round(ends.min() * 0.4)
    tip = drop[:, :, start:].argmax(-1) + start
    strength = np.take_along_axis(drop, tip[..., None], axis=-1)[..., 0]
    return tip + distance // 2, strength


@torch.random.fork_rng(devices=[])
def learn(features, tip, keep, radius, seed):
    """Learn which columns are occupied, without a length or position input."""
    torch.manual_seed(seed)
    x = torch.from_numpy(features[keep])
    end = torch.from_numpy(tip[keep])[:, None]
    u = torch.arange(x.shape[-1])
    target = (u < end).float()
    valid = (u >= 2 * radius) & ((u - end).abs() > radius // 4)
    net = nn.Sequential(
        nn.Conv1d(x.shape[1], 16, 7, padding=3),
        nn.SiLU(),
        nn.Conv1d(16, 12, 5, padding=2),
        nn.SiLU(),
        nn.Conv1d(12, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    for _ in range(160):
        ids = torch.randint(len(x), (24,))
        pred = net(x[ids])[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(
            pred[valid[ids]], target[ids][valid[ids]]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def decode(evidence, start):
    """Maximize support for one contiguous part ending at an unknown position."""
    return evidence[..., start:].cumsum(-1).argmax(-1) + start + 1


def frequency(features, ends, radius):
    stop = round(ends.min() * 0.8)
    start = round(radius * 1.5)
    signal = features[:, :, 1:3, start:stop].mean(2)
    window = np.hanning(signal.shape[-1])
    amplitude = abs(np.fft.rfft(signal * window, axis=-1)).mean((0, 1))
    first = max(2, round(len(window) / radius))
    return (first + amplitude[first:].argmax()) / len(window)


def oriented(images, obs, nt):
    ends, radius, positions, _, confidence, _, features = obs
    freq = frequency(features[:nt], ends, radius)
    _, u, v = grid(ends, radius)
    along = np.arange(round(radius * 1.4), round(ends.min() * 0.66), dtype="f")
    across = np.linspace(-radius * 1.5, radius * 1.5, 9, dtype="f")
    coords = (
        along[None, None, :, None] * u[:, None, None, :]
        + across[None, :, None, None] * v[:, None, None, :]
    ).reshape(-1, len(along), 2)
    wave = np.exp(2j * np.pi * freq * along) * np.hanning(len(along))
    wave = (wave - wave.mean()).astype("complex64")
    result = []
    for im, points in zip(images, positions, strict=True):
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        for point in points:
            bank = (
                cv.remap(gray, coords + point, None, cv.INTER_LINEAR)
                .reshape(len(u), 9, -1)
                .astype("f")
            )
            center = bank[:, 2:7].mean(1)
            sides = (bank[:, :2].mean(1) + bank[:, -2:].mean(1)) / 2
            contrast = (center - sides).clip(-50, 120).mean(-1)
            power = np.abs(center @ wave) / np.abs(wave).sum()
            best = (contrast + power * 4).argmax()
            result.append(
                sample(
                    gray,
                    point,
                    (
                        coords.reshape(len(u), 9, -1, 2)[best],
                        u[best : best + 1],
                        v[best : best + 1],
                    ),
                    ends,
                    radius,
                )
            )
    direction, score, x = map(np.stack, zip(*result, strict=True))
    return (
        ends,
        radius,
        positions,
        direction.reshape(-1, 2, 2),
        confidence,
        score.reshape(-1, 2),
        x.reshape(features.shape),
    )


def infer(obs, nt, held, seed):
    ends, radius, _positions, _direction, confidence, contrast, x = obs
    tip, strength = direct(x, ends, radius)
    keep = (abs(tip[..., None] - ends).min(-1) < radius) & (strength > 0.35)
    if any(not (keep[:nt] & (abs(tip[:nt] - e) < radius)).any() for e in ends):
        return None
    model = learn(x[:nt], tip[:nt], keep[:nt], radius, seed)
    with torch.no_grad():
        ev = (
            model(torch.from_numpy(x.reshape(-1, x.shape[-2], x.shape[-1])))[:, 0]
            .reshape(len(x), 2, -1)
            .numpy()
        )
    neural = decode(np.tanh(ev), radius * 2)
    normal = np.array(
        [np.median(tip[:nt][keep[:nt] & (abs(tip[:nt] - e) < radius)]) for e in ends]
    )
    separation = normal[1] - normal[0]
    short = normal[0] - separation / 2
    reliable = (confidence > 0) & (contrast >= contrast[:held].min())
    agreed = (np.abs(neural - tip) < radius) & (strength > 0.35) & reliable
    axis = np.arange(x.shape[-1])
    extension = (axis > normal[0] + radius / 2) & (axis < normal[1] - radius / 2)
    evidence = np.tanh(ev[..., extension]).mean(-1)
    conflict = np.maximum(evidence.min(1), -evidence.max(1))
    duplicate = conflict > conflict[:held].max()
    return (
        {
            "direct": (tip, (tip < short) & reliable),
            "neural": (neural, (neural < short) & reliable),
            "agreement": (neural, (neural < short) & agreed),
        },
        normal,
        duplicate,
    )


def draw(shape, point, direction, lo, hi, radius):
    perp = np.array([-direction[1], direction[0]])
    corners = [
        point + direction * dist + perp * side
        for dist, side in ((lo, -radius), (hi, -radius), (hi, radius), (lo, radius))
    ]
    mask = np.zeros(shape, "B")
    cv.fillConvexPoly(mask, np.rint(corners).astype("i"), 1)
    return mask > 0


def distinct(positions, directions, lengths, radius):
    tips = positions + directions * lengths[:, None]
    return np.linalg.norm(tips - positions[::-1], axis=1) > 2 * radius


def render(obs, info, i, shape):
    _, radius, positions, directions, *_ = obs
    pairs, normal, duplicate = info
    masks = {}
    for key, (tip, active) in pairs.items():
        for paired in (False, True):
            mask = np.zeros(shape, bool)
            for j in np.flatnonzero(active[i]):
                target = int(paired and tip[i, 1 - j] < normal.mean())
                mask |= draw(
                    shape,
                    positions[i, j],
                    directions[i, j],
                    tip[i, j],
                    normal[target],
                    radius,
                )
            masks[key + ("_peer" if paired else "")] = mask
    masks["duplicate"] = np.zeros(shape, bool)
    if duplicate[i]:
        for j in range(2):
            masks["duplicate"] |= draw(
                shape, positions[i, j], directions[i, j], *normal, radius
            )
    masks["combined"] = (
        masks["agreement_peer"] if masks["agreement_peer"].any() else masks["duplicate"]
    )
    lengths = pairs["neural"][0][i]
    independent = distinct(positions[i], directions[i], lengths, radius)
    for name in ("agreement", "neural"):
        result = np.zeros(shape, bool)
        for j in np.flatnonzero(pairs[name][1][i] & independent):
            target = int(lengths[1 - j] < normal.mean())
            result |= draw(
                shape,
                positions[i, j],
                directions[i, j],
                lengths[j],
                normal[target],
                radius,
            )
        if not result.any() and independent.any():
            result = masks["duplicate"]
        masks["distinct_" + name] = result
    return masks


def verified(obs, lengths, nt):
    ends, radius, positions, directions, _, _, x = obs
    # A track measured in reverse shares its midpoint with the other estimate.
    mid = positions + directions * lengths[..., None] / 2
    distance = np.linalg.norm(mid[:, 0] - mid[:, 1], axis=1)
    opposed = (directions[:, 0] * directions[:, 1]).sum(1) < 0
    shared = opposed & (distance < 2 * radius)
    texture = x[:, :, 5:7, round(1.4 * radius) : round(ends.min() / 2)].mean((2, 3))
    return ~shared & (texture.min(1) >= texture[:nt].min())


def prepare(raw, rot, nt, held, seed):
    states = [
        (prefix, obs, infer(obs, nt, held, seed))
        for prefix, obs in [("initial", raw), ("texture", rot)]
    ]

    if any(info is None for _, _, info in states):
        return None
    accept = verified(rot, states[1][2][0]["neural"][0], nt)

    def inspect(i, prior):
        masks = {"prior": prior}
        for prefix, obs, info in states:
            for name, mask in render(obs, info, i, prior.shape).items():
                masks[prefix + "_" + name] = prior if prior.any() else mask
        for key in ("agreement", "neural"):
            masks["verified_" + key] = (
                masks["texture_distinct_" + key] if accept[i] else prior
            )
        return masks

    return inspect


def review(images, scan, nt, held, seed):
    if len(scan[0]) != 2 or any(count != 1 for _, count in scan[0]):
        return None
    raw = observe(images, scan, nt, seed)
    return prepare(raw, oriented(images, raw, nt), nt, held, seed)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in survival.run(list(map(Path, sys.argv[1:])), review=review):
        print(line, flush=True)
