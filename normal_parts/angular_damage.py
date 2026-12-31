"""Review broad inventory warnings with a neural model of angular damage."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .logical_scan_check import count
from .mobile_counts import GROUPS, candidates, discover, gray, read

METHODS = ("wide", "empty", "review")


def gradient(im):
    x = cv.Sobel(im, cv.CV_32F, 1, 0)
    y = cv.Sobel(im, cv.CV_32F, 0, 1)
    return np.minimum(cv.magnitude(x, y), 120)


def locate(im, templates, n):
    intensity, edges = templates
    a = np.maximum(
        *[
            cv.matchTemplate(x, t, cv.TM_CCOEFF_NORMED)
            for x, t in ((im.astype("f"), intensity), (gradient(im), edges))
        ]
    )
    y, x = np.where(cv.dilate(a, np.ones((31, 31), "B")) == a)
    idx = np.argsort(-a[y, x])[:n]
    result = np.tile([14.0, 14.0, -1.0], (n, 1))
    result[: len(idx)] = np.stack([x + 14, y + 14, a[y, x]], 1)[idx]
    return result


def polar(x):
    a = np.arange(32) * 2 * np.pi / 32
    y, z = (
        np.rint(
            np.arange(14)[:, None] * np.array([np.sin(a), np.cos(a)])[:, None]
        ).astype(int)
        + 14
    )
    return torch.tensor(x[..., y, z].reshape(-1, 14, 32), dtype=torch.float32) / 128 - 1


@torch.random.fork_rng(devices=[])
def fit(x, seed):
    torch.manual_seed(seed)
    nn = torch.nn
    net = nn.Sequential(
        nn.Conv1d(14, 32, 5, padding=2, padding_mode="circular"),
        nn.ReLU(),
        nn.Conv1d(32, 16, 5, padding=2, padding_mode="circular"),
        nn.ReLU(),
        nn.Conv1d(16, 1, 1),
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    for _ in range(450):
        b = x[torch.randint(len(x), (96,))].clone()
        mask = (
            torch.arange(32)[None, :] - torch.randint(32, (96, 1))
        ) % 32 < torch.randint(3, 14, (96, 1))
        mask[:16] = True
        mask[48:] = False
        alpha = (
            (torch.arange(14)[None, :, None] < torch.randint(9, 16, (96, 1, 1)))
            * (0.65 + torch.rand(96, 1, 1) * 0.35)
            * mask[:, None, :]
        )
        bg = b[:, :4].mean((1, 2), keepdim=True) + 0.04 * torch.randn_like(b)
        b[:, 5:] += ((bg - b) * alpha)[:, 5:]
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(b)[:, 0], mask.float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def sample(images, templates, n):
    peaks = np.stack([locate(im, templates, n) for im in images])
    crops = np.stack(
        [
            [im[y - 14 : y + 15, x - 14 : x + 15] for x, y in pp[:, :2].astype(int)]
            for im, pp in zip(images, peaks, strict=True)
        ]
    )
    return peaks, polar(crops)


@torch.no_grad()
def response(model, inputs, limit):
    peaks, x = inputs
    z = model(x).numpy().reshape(*peaks.shape[:2], 32)
    scores = (z + np.roll(z, 1, 2) + np.roll(z, -1, 2)) / 3
    b = x.numpy().reshape(*peaks.shape[:2], 14, 32) * 128 + 128
    support = (b[:, :, 6:10].max(2) - b[:, :, 2:5].mean(2) > 50).mean(2)
    valid = (
        (support >= 0.6)
        & (peaks[:, :, 2] > 0.45)
        & (peaks[:, :, 2] < limit)
        & (z.min(2) <= 0)
    )
    return np.where(valid, scores.max(2), -np.inf), scores


def segment(shape, center, z, radii):
    y, x = np.indices(shape)
    dx = x - center[0]
    dy = y - center[1]
    r = np.hypot(dx, dy)
    idx = np.rint(np.arctan2(dy, dx) * 16 / np.pi).astype(int) % 32
    return (r >= radii[0]) & (r <= radii[1]) & ((z[idx] > 0) | (np.mean(z > 0) > 0.5))


def fit_normal(train, validation, spec, seed):
    n = spec[4]
    crops = np.stack(
        [
            cv.getRectSubPix(im, (29, 29), tuple(map(float, xy)))
            for im in train
            for xy in candidates(im, spec)
        ]
    )
    templates = crops.mean(0).astype("f"), np.mean([gradient(i) for i in crops], 0)
    profile = polar(templates[0]).mean((0, 2)).numpy()
    bright = np.flatnonzero(profile > (profile.max() + profile[0]) / 2)
    if not len(bright):
        return None
    radii = [int(bright.min()), int(bright.max()) + 1]
    peaks, x = sample(train, templates, n)
    limit = float(np.median(peaks[:, -1, 2]))
    if limit <= 0.45:
        return None
    model = fit(x, seed)
    val, _ = response(model, sample(validation, templates, n), limit)
    threshold = 1.1 * max(0.0, float(val.max()))
    return templates, radii, limit, model, threshold


def collect(root, seed, cache=None):
    def load(g, limit=None):
        if cache is not None:
            return cache[g][:limit]
        folder = root / {"train": "train/good", "val": "validation/good"}.get(
            g, "test/" + g
        )
        return np.stack([gray(p) for p in sorted(folder.glob("*.png"))[:limit]])

    spec = discover(load("train", 64))
    if spec[0] < 0.6:
        return None
    n = spec[4]

    def normalize(g):
        ims = load(g)
        scale = 6 / spec[3]
        if scale != 1:
            ims = np.stack([cv.resize(im, None, fx=scale, fy=scale) for im in ims])
        return ims if spec[1] == 1 else 255 - ims

    learned = fit_normal(normalize("train"), normalize("val"), spec, seed)
    if learned is None:
        return None
    templates, radii, limit, model, threshold = learned
    records = {}
    for g in GROUPS:
        images = normalize(g)
        inputs = sample(images, templates, n)
        scores, z = response(model, inputs, limit)
        for i, path in enumerate(sorted((root / "test" / g).glob("*.png"))):
            k = scores[i].argmax()
            score = float(scores[i, k])
            if score <= threshold:
                continue
            center = inputs[0][i, k, :2]
            mask = segment(images.shape[1:], center, z[i, k], radii)
            shape = read(path).shape[:2]
            pred = (
                cv.resize(mask.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST)
                > 0
            )
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            records[g + "/" + path.stem] = [score, pred.size, *count(pred, truth)]
    return {
        "agreement": spec[0],
        "limit": limit,
        "radii": radii,
        "threshold": threshold,
        "images": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps({p.name: collect(p, args.seed) for p in args.roots}, allow_nan=False)
    )
