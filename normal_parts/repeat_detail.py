"""Find repeated, high-contrast landmarks and compare aligned surface detail."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .data import read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS
from .variant_positions import align, highpass, peak


def gray(path):
    return cv.cvtColor(read(path), cv.COLOR_BGR2GRAY)


def locate(im, xy, t):
    x, y = xy
    r = len(t)
    a, b, score = peak(im[y - r : y + r, x - r : x + r], t)
    return x + a - r, y + b - r, score


def discover(images):
    n = 2 * (max(images.shape[1:]) // 20) + 1
    if min(images.shape[1:]) <= 2 * n:
        return None
    k = n // 2
    high = np.stack([highpass(im) for im in images])
    power = cv.blur(np.mean(abs(high), 0), (n, n))
    power[:n] = power[-n:] = 0
    power[:, :n] = power[:, -n:] = 0
    y, x = map(int, np.unravel_index(power.argmax(), power.shape))
    if not power[y, x] > 0:
        return None
    t = align(high, (x, y), (k, k))
    scores = np.array([locate(im, (x, y), t)[2] for im in high])
    if np.quantile(scores, 0.1) < 0.75:
        return None
    # Periodic backgrounds can yield equally convincing matches a pitch apart.
    matches = cv.matchTemplate(
        t, t[n // 4 : -n // 4, n // 4 : -n // 4], cv.TM_CCOEFF_NORMED
    )
    matches[n // 8 : -n // 8, n // 8 : -n // 8] = 0
    if matches.max() > 0.8:
        return None
    return (x, y), t


def find(root):
    paths = sorted((root / "train/good").glob("*.png"))
    return discover(np.stack([gray(p) for p in paths[:: max(1, len(paths) // 40)]]))


def extract(im, landmark):
    xy, t = landmark
    x, y, v = locate(highpass(im), xy, t)
    side = 3 * len(t) - 2
    return cv.getRectSubPix(im, (side, side), (x, y)), (x, y), v


def register(patch, reference):
    r = len(patch) // 2
    k = r // 3
    sl = np.s_[r - k : r + k + 1, r - k : r + k + 1]
    matrix = np.eye(2, 3, dtype="f")
    try:
        _, w = cv.findTransformECC(
            reference[sl],
            cv.GaussianBlur(patch, (5, 5), 1)[sl],
            matrix.copy(),
            cv.MOTION_EUCLIDEAN,
            (3, 15, 0.0005),
        )
        w[:, 2] += (np.eye(2) - w[:, :2]) @ np.array([r - k] * 2)
        if abs(w[0, 1]) < 0.15 and np.max(abs(w[:, 2])) < 0.26 * r:
            matrix = w
    except cv.error:
        pass
    return cv.warpAffine(
        patch, matrix, patch.shape[::-1], flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    ), matrix


def project(mask, xy, matrix, shape):
    w = matrix.copy()
    w[:, 2] += np.array(xy) - len(mask) // 2
    return cv.warpAffine(mask.astype("B"), w, shape[::-1], flags=cv.INTER_NEAREST) > 0


def support(mu):
    _, bright = cv.threshold(mu.astype("B"), 0, 255, cv.THRESH_OTSU)
    filled = cv.morphologyEx(bright, cv.MORPH_CLOSE, np.ones((13, 13), "B"))
    _, idx = cv.connectedComponents(filled)
    center = idx[len(mu) // 2, len(mu) // 2]
    return (idx == center) if center else np.zeros_like(mu, bool)


def features(patch, mu, sd):
    z = (patch - mu) / (sd + 6)
    return np.dstack(
        [patch / 128 - 1, mu / 128 - 1, sd / 32, z / 4, abs(z) / 4]
    ).astype("f")


def learn(bank, mu, sd, region, seed, *, soft=True):
    import torch
    from torch import nn

    rng = np.random.default_rng(seed)
    y, x = np.where(region)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Conv2d(5, 12, 5, padding=2),
            nn.LeakyReLU(0.15),
            nn.Conv2d(12, 12, 3, padding=2, dilation=2),
            nn.LeakyReLU(0.15),
            nn.Conv2d(12, 1, 3, padding=1),
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
        for step in range(240):
            batch = []
            targets = []
            for j in range(12):
                i = rng.integers(len(y))
                v, u = np.clip([y[i] - 24, x[i] - 24], 0, len(mu) - 48)
                sl = np.s_[v : v + 48, u : u + 48]
                p = bank[rng.integers(len(bank))][sl].copy()
                target = np.zeros((48, 48), "f")
                if j % 3:
                    center = tuple(map(int, rng.integers(13, 35, 2)))
                    size = tuple(map(int, rng.integers(4, 18, 2)))
                    cv.ellipse(
                        target, center, size, float(rng.uniform(0, 180)), 0, 360, 1, -1
                    )
                    if j % 2:
                        fill = cv.dilate(p, np.ones((11, 11), "B"))
                        target *= np.float32(fill.astype("f") - p > 25)
                    else:
                        fill = rng.uniform(0, 255)
                    if soft:
                        alpha = cv.GaussianBlur(target, (7, 7), rng.uniform(0.35, 1.1))
                        if j % 2:
                            alpha = cv.dilate(alpha, np.ones((3, 3), "B"))
                        fill = fill + rng.normal(0, rng.uniform(1, 8), p.shape)
                        p = np.uint8(np.clip(p * (1 - alpha) + fill * alpha, 0, 255))
                    else:
                        p = np.uint8(p * (1 - target) + fill * target)
                batch.append(features(p, mu[sl], sd[sl]))
                targets.append(target)
            logits = model(torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2))[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits,
                torch.from_numpy(np.stack(targets)),
                pos_weight=torch.tensor(3.0),
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    @torch.no_grad()
    def infer(patch):
        x = torch.from_numpy(features(patch, mu, sd)).permute(2, 0, 1)
        return model(x[None])[0, 0].numpy()

    return infer


def fit(root, landmark, seeds):
    images = (gray(p) for p in sorted((root / "train/good").glob("*.png")))
    return fit_grayscale(images, landmark, seeds)


def fit_grayscale(images, landmark, seeds):
    raw = [extract(image, landmark) for image in images]
    points = np.array([xy for _, xy, _ in raw])
    if points.std(0).max() < 2:
        return None
    ref = np.mean([p for p, _, _ in raw], 0).astype("B")
    bank = np.stack([register(p, ref)[0] for p, _, _ in raw])
    mu = bank.mean(0).astype("f")
    sd = bank.std(0).astype("f")
    region = support(mu)
    if not region.any():
        return None
    nets = [learn(bank, mu, sd, region, seed) for seed in seeds]

    def measure(im):
        p, xy, score = extract(im, landmark)
        q, matrix = register(p, ref)
        z = abs(q - mu) / (sd + 6)
        return (
            [
                cv.blur(z * region, (5, 5)),
                *[
                    cv.blur(np.where(region, infer(q), -20).astype("f"), (5, 5))
                    for infer in nets
                ],
            ],
            xy,
            matrix,
            score,
        )

    return measure


def outlines(z, level):
    # Compare tight predictions and tolerance for the penumbra around an edit.
    binary = (z > level).astype("B")
    return [cv.dilate(binary, np.ones((w, w), "B")) > 0 for w in (3, 9)]


METHODS = (
    "residual",
    "residual_wide",
    "neural",
    "neural_wide",
    "confirmed",
    "confirmed_wide",
    "hybrid",
    "verified_residual",
)


def select(peaks, limits, score, floor, idx):
    if score < 0.5 * floor:
        return [None] * len(METHODS)
    z = peaks[0] > limits[0]
    net = peaks[idx] > limits[idx]
    return [
        (0, 0) if z else None,
        (0, 1) if z else None,
        (idx, 0) if net else None,
        (idx, 1) if net else None,
        (idx, 0) if z and net else None,
        (idx, 1) if z and net else None,
        (idx, 1) if z and net else (0, 1) if z else None,
        (0, 0) if z and net else None,
    ]


def localize(im, prior, measure, limits, floor, idx):
    """Add a confirmed outline to an empty prediction on the grayscale grid."""
    if prior.any() or measure is None:
        return prior
    fields, xy, matrix, score = measure(im)
    peaks = [float(z.max()) for z in fields]
    if select(peaks, limits, score, floor, idx)[-1] is None:
        return prior
    return project(outlines(fields[0], 2)[0], xy, matrix, im.shape)


def fit_images(train, valid, seed):
    """Align recurring landmarks and calibrate a single detector on healthy images."""

    def luminance(image):
        return cv.cvtColor(image, cv.COLOR_BGR2GRAY)

    subset = train[:: max(1, len(train) // 40)]
    landmark = discover(np.stack([luminance(im) for im in subset]))
    if landmark is None:
        return None
    measure = fit_grayscale(map(luminance, train), landmark, (seed,))
    if measure is None:
        return None
    calibration = [measure(luminance(im)) for im in valid]
    limits = np.max([[z.max() for z in row[0]] for row in calibration], 0)
    floor = min(row[3] for row in calibration)

    def predict(image, prior):
        return localize(luminance(image), prior, measure, limits, floor, 1)

    return predict


def collect(root):
    landmark = find(root)
    if landmark is None:
        return None
    measure = fit(root, landmark, (42, 7))
    if measure is None:
        return None
    healthy = [
        measure(gray(p)) for p in sorted((root / "validation/good").glob("*.png"))
    ]
    limits = np.max([[z.max() for z in row[0]] for row in healthy], 0)
    floor = min(row[3] for row in healthy)
    records = {
        "xy": landmark[0],
        "limits": limits.tolist(),
        "floor": floor,
        "images": {},
    }
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = gray(path)
            fields, xy, matrix, score = measure(im)
            peaks = [float(z.max()) for z in fields]
            if not np.any(peaks > limits):
                continue
            masks = [
                [project(m, xy, matrix, im.shape) for m in outlines(z, t)]
                for z, t in zip(fields, (2, 0, 0), strict=True)
            ]
            truth = (
                np.zeros_like(im, bool)
                if group == "good"
                else load_mask(root, group, path, im.shape)
            )
            counts = [[count(m, truth)[1:] for m in pair] for pair in masks]
            records["images"][group + "/" + path.stem] = [
                int(truth.sum()),
                score,
                peaks,
                counts,
            ]
    return records


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps({root.name: collect(root) for root in args.roots}, allow_nan=False)
    )
