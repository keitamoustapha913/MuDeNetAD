"""Recognize synthetic surface changes from the direction and spread of edges."""

import argparse
import json
import math
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from . import change_regions, surface_choice, surface_indent
from .data import load_normals, read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS
from .surface_palette import Palette


def describe(image, chromatic=False):
    a = image.astype("f")
    gray = cv.cvtColor(a, cv.COLOR_BGR2GRAY)
    dx = cv.Sobel(gray, cv.CV_32F, 1, 0)
    dy = cv.Sobel(gray, cv.CV_32F, 0, 1)
    mag = cv.magnitude(dx, dy)
    layers = []
    for k in (3, 9, 23, 51):

        def pool(x, k=k):
            return cv.blur(x, (k, k))[::3, ::3]

        mean = pool(mag)
        # Signed gradients cancel at opposing edges, but their axes still agree.
        direction = cv.magnitude(pool(dx), pool(dy)) / (mean + 1)
        axis = cv.magnitude(pool(dx * dx - dy * dy), pool(2 * dx * dy)) / (
            pool(dx * dx + dy * dy) + 1
        )
        detail = np.log1p(pool(abs(gray - cv.blur(gray, (k, k)))))
        layers.extend([pool(a), detail, mean, direction, axis])
    if chromatic:
        for k in (3, 9, 23):
            diff = a - cv.blur(a, (k, k))
            for z in (abs(diff), np.ptp(diff, axis=2)):
                layers.append(np.log1p(cv.blur(z, (k, k))[::3, ::3]))
    return np.dstack(layers)


def region(mask):
    x, y, w, h = cv.boundingRect(mask.astype("uint8"))
    return np.s_[y : y + h, x : x + w]


def examples(images, mask, chromatic=False, sample_seed=42):
    crop = region(mask)
    inside = mask[crop][::3, ::3]
    if min(mask.shape) < 96 or not inside.any():
        raise ValueError("Surface is too small")
    rng = np.random.default_rng(sample_seed)
    normal = []
    for im in images:
        a = describe(im[crop], chromatic)[inside]
        normal.append(a[rng.integers(len(a), size=1536)])
    y, x = np.where(mask)
    rng = np.random.default_rng(sample_seed)
    altered = []
    for i, j in rng.integers([len(images), len(y)], size=(2600, 2)):
        v, u = np.clip((y[j] - 48, x[j] - 48), 0, np.array(mask.shape) - 96)
        patch = images[i, v : v + 96, u : u + 96]
        edit = surface_indent.damage if rng.random() < 0.5 else surface_choice.split
        changed, target = edit(patch, patch, rng)
        cy, cx = np.where(target[::3, ::3] > 0.5)
        if len(cy):
            s = rng.integers(len(cy), size=32)
            altered.append(describe(changed, chromatic)[cy[s], cx[s]])
    return torch.from_numpy(np.concatenate(normal)), torch.from_numpy(
        np.concatenate(altered)
    )


@torch.random.fork_rng(devices=[])
def fit(data, seed, steps=1400):
    torch.manual_seed(seed)
    x, edited = data
    mu = x.mean(0)
    sd = x.std(0).clamp_min(0.01)
    x = (x - mu) / sd
    net = nn.Sequential(
        nn.Linear(x.size(1), 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        y = x[torch.randint(len(x), (768,))]
        alt = (edited[torch.randint(len(edited), (768,))] - mu) / sd
        c, d = net(torch.cat([y, alt])).chunk(2)
        loss = (nn.functional.softplus(c) + nn.functional.softplus(-d)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), mu, sd


@torch.no_grad()
def field(model, features, inside, window=9):
    net, mu, sd = model
    z = net((torch.from_numpy(features) - mu) / sd).numpy()[:, :, 0]
    return cv.blur(z.clip(0) * inside, (window, window))


def outline(score, mask, fraction):
    peak = np.unravel_index(score.argmax(), score.shape)
    _, labels = cv.connectedComponents(np.uint8(score >= fraction * score[peak]))
    crop = region(mask)
    out = np.zeros_like(mask, bool)
    h, w = out[crop].shape
    out[crop] = (
        cv.resize(
            np.uint8(labels == labels[peak]), (w, h), interpolation=cv.INTER_NEAREST
        )
        > 0
    )
    return out & mask


def learn(root, chromatic=False, sample_seed=42, window=9):
    train = load_normals(root / "train/good")
    mask = change_regions.select(train)
    if mask is None or min(mask.shape) < 96:
        return None
    valid = (read(p) for p in sorted((root / "validation/good").glob("*.png")))
    return learn_region(train, valid, mask, (42, 7), chromatic, sample_seed, window)


def learn_region(train, valid, mask, seeds, chromatic, sample_seed, window):
    data = examples(train, mask, chromatic, sample_seed)
    models = {str(s): fit(data, s) for s in seeds}
    crop = region(mask)
    inside = mask[crop][::3, ::3]

    def fields(im):
        desc = describe(im[crop], chromatic)
        return {s: field(model, desc, inside, window) for s, model in models.items()}

    cal = [fields(im) for im in valid]
    limits = {s: max(float(f[s].max()) for f in cal) for s in models}

    def predict(im):
        return {
            s: (float(f.max()), [outline(f, mask, t) for t in (0.6, 0.3)])
            for s, f in fields(im).items()
            if f.max() > limits[s]
        }

    return limits, predict


def accepts(peak, limit):
    return peak > 1.05 * limit


def choose(previous, gray, color, index=1):
    """Apply a margin to broad responses and fall back to local color detail."""
    if previous.any():
        return previous
    if gray is not None and accepts(gray[0], gray[1]):
        return gray[2][index]
    return previous if color is None else color[2][index]


def inspector(root, seed):
    first = learn(root)
    if first is None:
        return lambda im, previous: previous
    second = learn(root, chromatic=True, window=3)

    return combine(first, second, seed)


def fit_images(train, valid, seed, *, refine=False):
    """Reuse the learned material for both scales of edge inspection."""
    mask = change_regions.select(train)
    if mask is None or min(mask.shape) < 96:
        return None
    broad = learn_region(train, valid, mask, (seed,), False, 42, 9)
    local = learn_region(train, valid, mask, (seed,), True, 42, 3)
    palette = Palette.fit(train, valid, mask) if refine else None
    return combine(broad, local, seed, palette)


def combine(first, second, seed, palette=None):
    def inspect(im, previous):
        if previous.any():
            return previous

        def proposal(stage):
            limits, predict = stage
            value = predict(im).get(str(seed))
            return None if value is None else (value[0], limits[str(seed)], value[1])

        result = choose(previous, proposal(first), proposal(second))
        return result if palette is None else palette.refine(im, result)

    return inspect


def collect(root, chromatic, sample_seed, window=9):
    model = learn(root, chromatic, sample_seed, window)
    if model is None:
        return None
    limits, predict = model
    records = {s: {"limit": l, "images": {}} for s, l in limits.items()}
    for group in GROUPS:
        for p in sorted((root / "test" / group).glob("*.png")):
            im = read(p)
            proposals = predict(im)
            if not proposals:
                continue
            truth = (
                np.zeros(im.shape[:2], bool)
                if group == "good"
                else load_mask(root, group, p, im.shape[:2])
            )
            for s, (peak, masks) in proposals.items():
                records[s]["images"][group + "/" + p.stem] = [
                    peak,
                    int(truth.sum()),
                    [count(m, truth)[1:] for m in masks],
                ]
    return records


def verify(actual, expected):
    """Allow small floating point noise but require exact mask counts and decisions."""
    if actual.keys() != expected.keys():
        raise ValueError("Product set changed")
    for p, runs in actual.items():
        ref = expected[p]
        if runs is None and ref is None:
            continue
        if (
            runs is None
            or ref is None
            or set(runs) != {"42", "7"}
            or runs.keys() != ref.keys()
        ):
            raise ValueError("Surface eligibility or seeds changed")
        for seed, run in runs.items():
            a, b = run["limit"], ref[seed]["limit"]
            images, old = run["images"], ref[seed]["images"]
            if not math.isclose(a, b, abs_tol=1e-4) or images.keys() != old.keys():
                raise ValueError("Calibration or proposals changed")
            for key, (peak, t, masks) in images.items():
                previous, total, pairs = old[key]
                if (
                    not math.isclose(peak, previous, abs_tol=1e-4)
                    or accepts(peak, a) != accepts(previous, b)
                    or (peak > a) != (previous > b)
                    or t != total
                    or masks != pairs
                ):
                    raise ValueError(f"Changed evidence for {p}/{seed}/{key}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--chromatic", action="store_true")
    parser.add_argument("--window", type=int, choices=(3, 9), default=9)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    records = {
        r.name: collect(r, args.chromatic, args.sample_seed, args.window)
        for r in args.roots
    }
    payload = json.dumps(records, separators=(",", ":"), allow_nan=False)
    if args.verify:
        verify(json.loads(payload), json.loads(args.verify.read_text()))
        print("Matched decisions and pixel counts")
    else:
        print(payload)
