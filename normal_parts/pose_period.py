"""Learn to recognize shortened repeating surfaces from compressed normal profiles."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from . import endpoint_direction as ed
from . import length_completion, pose_shortfall
from . import pose_inventory as pi
from .data import read
from .logical_scan_check import count
from .pose_shortfall import SEEDS
from .role_vacancy_check import GROUPS


def spectrum(im, q, sz):
    k, _, o, a, _ = q
    x = o + np.arange(round(sz[k]))[:, None] * a
    grid = x[:, None, :] + np.arange(-6, 7)[None, :, None] * a[::-1] * [1, -1]
    trace = cv.remap(
        cv.cvtColor(im, cv.COLOR_BGR2GRAY), grid.astype("f"), None, cv.INTER_LINEAR
    ).astype("f")
    return np.abs(np.fft.rfft(np.diff(trace, axis=0), n=256, axis=0)).mean(1)


def wavelength(images, obs, sizes):
    spectra = np.stack(
        [
            spectrum(im, q, sizes)
            for im, v in zip(images, obs, strict=True)
            for s in SEEDS
            for q in v[s][:2]
        ]
    )
    index = np.median(spectra, 0).argmax()
    return 256 / int(index) if index else None


def linescan(g, q, sizes):
    kind, _, o, a, _ = q
    c = o + a * sizes[kind] / 2
    rad = int(sizes[-1] * 0.8)
    t, u = np.mgrid[-12:13, -14:15].reshape(2, -1)
    theta = np.arctan2(a[1], a[0]) + t * np.pi / 72
    ax = np.stack([np.cos(theta), np.sin(theta)], 1)
    start = c + ax[:, ::-1] * [1, -1] * u[:, None] * 2
    x = np.arange(-rad, rad + 1)
    grid = start[:, None] + ax[:, None] * x[None, :, None]
    z = cv.remap(g, grid.astype("f"), None, cv.INTER_LINEAR).astype("f")
    return z, start, ax, x


def cohscan(g, q, sizes, wave):
    z, start, ax, x = linescan(g, q, sizes)
    phase = np.arange(z.shape[1]) * (2 * np.pi / wave)
    signal = z - cv.blur(z, (9, 1))

    def amp(t):
        return cv.blur((signal * t).astype("f"), (41, 1))

    a = cv.magnitude(amp(np.cos(phase)), amp(np.sin(phase)))
    a = a / (cv.blur(abs(signal), (41, 1)) + 3)
    a = a.reshape(25, 29, -1)
    spread = np.stack([cv.blur(p, (1, 6)) for p in a])
    mid = len(x) // 2
    weight = spread[:, :, mid - 60 : mid + 60].max(-1)
    i, j = np.unravel_index(weight.argmax(), weight.shape)
    l = i * 29 + j
    return start[l], ax[l], x, spread[i, j]


def center_index(z):
    mid = len(z) // 2
    return z[mid - 60 : mid + 60].argmax() + mid - 60


def pulse(row):
    z = row[3]
    j = center_index(z)
    return z[j - 60 : j + 61]


def encode(z):
    return 10 * (torch.maximum(z[..., :20].flip(-1), z[..., 21:]) - z[..., 20:21])


@torch.random.fork_rng(devices=[])
def symnet(x, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(20, 32), nn.SiLU(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(300):
        y = torch.randint(2, (128,))
        xp = x[torch.randint(len(x), (128,))]
        scale = torch.where(y > 0, 1.5 + torch.rand(128) * 1.5, torch.ones(128))
        idx = (scale[:, None] * torch.arange(-20, 21)).round().long() + 60
        z = xp.gather(1, idx)
        z = encode(z)
        pred = net(z + torch.randn_like(z) * 0.05)
        loss = nn.functional.binary_cross_entropy_with_logits(pred.flatten(), y.float())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def align_peak(g, row, sizes, ref, net):
    o, a, x, z = row[:4]
    center = o + a * x[center_index(z)]
    t, u, v = np.mgrid[-4:5, -3:4, -4:5].reshape(3, -1)
    theta = np.arctan2(a[1], a[0]) + t * np.pi / 72
    ax = np.stack([np.cos(theta), np.sin(theta)], 1)
    ax = np.vstack([ax, -ax])
    orig = (
        center
        + ax * (np.tile(v, 2)[:, None] * 2 - sizes[0] / 2)
        + ax[:, ::-1] * [1, -1] * np.tile(u, 2)[:, None] * 2
    )
    patches = pi.crop(g, orig, ax, sizes.min())
    sim = ed.correlation(patches, ref.mean(0), 0.59)
    idx = np.array([np.argmax(v) + i * len(v) for i, v in enumerate(np.split(sim, 2))])
    with torch.no_grad():
        logits = (
            net(torch.tensor(patches[idx, None, :, :18], dtype=torch.float32) / 128 - 1)
            .flatten()
            .numpy()
        )
    j = idx[logits.argmax()]
    return orig[j], ax[j], center


def segment(row, g, sizes, ref, net, span, expected):
    o, a, c = align_peak(g, row, sizes, ref, net)
    axis = row[1] * np.sign(row[1] @ a)
    side = axis[::-1] * [1, -1] * span / 2

    def mask(start):
        points = [
            start + axis * d + side * z
            for d in (span, expected - sizes[0] / 2)
            for z in (-1, 1)
        ]
        return (
            cv.fillConvexPoly(
                np.zeros_like(g), cv.convexHull(np.rint(points).astype("i")), 1
            )
            > 0
        )

    return mask(c), mask(o + a * sizes[0] / 2)


def profiles(gray, obs, sizes, wave):
    return {
        s: [cohscan(gray, q, sizes, wave) for q in row[:2]]
        for s, row in obs.items()
        if len(row) >= 2
    }


@torch.no_grad()
def scores(net, rows):
    x = torch.from_numpy(np.stack([pulse(row) for row in rows]))
    return net(encode(x[:, 40:81])).flatten().numpy()


def calibrate(images, rows, sizes, sets, reference, span, wave, train, validation):
    examples = ed.examples(images, rows, sizes)
    if examples is None:
        return None
    models = {}
    for s in SEEDS:
        ctx = length_completion.learn(sets, len(sizes), s)
        if ctx is None or ctx[1] != 2:
            return None
        expected = ctx[0](torch.eye(len(sizes))).argmax(1).tolist()
        groups = [v[s] for v in train if s in v]
        held = [v[s] for v in validation if s in v]
        if not groups or not held:
            return None
        x = torch.from_numpy(np.stack([pulse(row) for pair in groups for row in pair]))
        net = symnet(x, s)
        limit = max(float(scores(net, pair).max()) for pair in groups + held)
        models[s] = (net, limit, ed.fit(*examples, s), expected)
    return sizes, reference, span, wave, models


def learn(root):
    trained = pose_shortfall.learn(root)
    if trained is None:
        return None
    observe, _, training, validation = trained
    images, rows, sizes, sets, reference, span = pi.prepare(root)
    wave = wavelength(images, training, sizes)
    if wave is None or int(sizes[-1] * 0.8) < 120 or span >= sizes[0] / 2:
        return None

    def fields(ims, items):
        return [
            profiles(cv.cvtColor(im, cv.COLOR_BGR2GRAY), obs, sizes, wave)
            for im, obs in zip(ims, items, strict=True)
        ]

    held = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    params = calibrate(
        images,
        rows,
        sizes,
        sets,
        reference,
        span,
        wave,
        fields(images, training),
        fields(held, validation),
    )
    if params is None:
        return None
    return observe, params


def propose(gray, obs, params):
    sizes, ref, span, wave, models = params
    data = profiles(gray, obs, sizes, wave)
    values = {}
    masks = {}
    for s, parts in data.items():
        net, limit, direction, expected = models[s]
        result = scores(net, parts)
        i = int(result.argmax())
        values[s] = result.tolist()
        if values[s][i] > limit:
            partner = obs[s][1 - i][0]
            masks[s] = segment(
                parts[i], gray, sizes, ref, direction, span, sizes[expected[partner]]
            )
            # If both appear truncated, either could be the longer part.
            if result.min() > 0:
                both = np.logical_or.reduce(
                    [
                        segment(
                            part, gray, sizes, ref, direction, span, sizes[expected[0]]
                        )[1]
                        for part in parts
                    ]
                )
                masks[s] += (both,)
    return values, masks


def inspector(root, seed):
    trained = learn(root)

    def predict(image, previous):
        if trained is None:
            return previous
        observe, params = trained
        area = previous.sum()
        if params[2] ** 2 <= area <= params[2] * sum(params[0]):
            return previous
        _, masks = propose(
            cv.cvtColor(image, cv.COLOR_BGR2GRAY), observe(image), params
        )
        if len(masks) != 2:
            return previous
        if area < params[2] ** 2:
            return masks[seed][1]
        if all(len(pair) == 3 for pair in masks.values()):
            return masks[seed][2]
        return previous

    return predict


def record(root, trained):
    if trained is None:
        return None
    observe, params = trained
    _, _, span, wave, models = params
    output = {
        "span": float(span),
        "sizes": params[0].tolist(),
        "wave": wave,
        "limits": {s: v[1] for s, v in models.items()},
        "expected": {s: v[3] for s, v in models.items()},
        "test": {},
    }
    for g in GROUPS:
        for path in sorted((root / "test" / g).glob("*.png")):
            image = read(path)
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
            values, masks = propose(gray, observe(image), params)
            areas = {}
            if masks:
                truth = (
                    np.zeros_like(gray, bool)
                    if g == "good"
                    else load_mask(root, g, path, gray.shape)
                )
                areas = {
                    s: [count(m, truth) for m in pair] for s, pair in masks.items()
                }
            output["test"][g + "/" + path.stem] = [values, areas]
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    roots = parser.parse_args().roots
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: record(r, learn(r)) for r in roots},
            separators=(",", ":"),
            allow_nan=False,
        )
    )
