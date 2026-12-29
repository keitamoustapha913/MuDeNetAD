"""Transfer a pixel scoring rule across collections using normal ranges as inputs."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_surround_palette import MaterialCodes as SurroundCodes


def channels(image):
    """Measure brightness, chroma and detail at two spatial scales."""
    x = image.astype(np.float32)
    y = cv.cvtColor(x, cv.COLOR_BGR2GRAY)
    fields = []
    for k in (3, 11):
        smooth = cv.blur(x, (k, k))
        b, g, r = cv.split(smooth)
        fields.extend(
            [
                cv.blur(y, (k, k)),
                r - g,
                b - g,
                cv.blur(abs(y - cv.blur(y, (k, k))), (k, k)),
            ]
        )
    return np.stack(fields, axis=-1)


def chroma_indices(image):
    """Index all possible signed red-green and blue-green differences."""
    b, g, r = cv.split(cv.blur(image, (3, 3)).astype(np.int16))
    return r - g + 255, b - g + 255


@dataclass
class Envelope:
    low: np.ndarray
    high: np.ndarray
    scale: np.ndarray
    distances: np.ndarray | None = None
    codes: SurroundCodes | None = None

    @classmethod
    def learn(cls, images, *, palette=False, surround=False, relative=False):
        if relative and not surround:
            raise ValueError("Relative distance needs neighborhood codes")
        if surround and palette:
            raise ValueError("Choose one color reference")
        codes = None
        missing = None
        if surround:
            images = list(images)
            if len(images) < 2:
                raise ValueError("Need at least two reference images")
            codes = SurroundCodes.learn(images)
            missing = np.ones((int(codes.lookup.max()) + 1, 511, 511), np.uint8)
        elif palette:
            missing = np.ones((511, 511), np.uint8)
        n = 0
        for image in images:
            if missing is not None:
                indices = chroma_indices(image)
                if codes is not None:
                    indices = (codes.indices(image), *indices)
                missing[indices] = 0
            x = channels(image)
            n += 1
            if n == 1:
                low, high, mean, m2 = x.copy(), x.copy(), x.copy(), np.zeros_like(x)
            else:
                np.minimum(low, x, out=low)
                np.maximum(high, x, out=high)
                delta = x - mean
                mean += delta / n
                m2 += delta * (x - mean)
        if n < 2:
            raise ValueError("Need at least two reference images")
        distances = None
        if missing is not None:

            def distance(table):
                return cv.distanceTransform(table, cv.DIST_L2, cv.DIST_MASK_PRECISE)

            distances = (
                distance(missing)
                if codes is None
                else np.stack([distance(table) for table in missing])
            )
        if relative:
            # log(1 + relative) is the gap between conditional and global log distances.
            global_distance = distances.min(axis=0)
            distances = (distances - global_distance) / (1 + global_distance)
        return cls(low, high, np.sqrt(m2 / n) + 2, distances, codes)

    def inputs(self, image):
        x = channels(image)
        excess = np.maximum(np.maximum(x - self.high, self.low - x), 0) / self.scale
        strength = excess.max(-1)
        global_features = []
        if self.distances is not None:
            indices = chroma_indices(image)
            if self.codes is not None:
                indices = (self.codes.indices(image), *indices)
            global_features.append(np.log1p(self.distances[indices])[..., None])
        return np.concatenate(
            [
                np.log1p(excess),
                np.log1p(self.scale),
                *global_features,
                *[np.log1p(cv.blur(strength, (k, k)))[..., None] for k in (3, 9, 21)],
            ],
            axis=-1,
        )


def altered(image, rng, *, center=None):
    mask = np.zeros(image.shape[:2], np.uint8)
    h, w = mask.shape
    if center is None:
        center = (int(rng.integers(w)), int(rng.integers(h)))
    axes = (int(rng.integers(4, 28)), int(rng.integers(1, 10)))
    cv.ellipse(mask, center, axes, float(rng.uniform(0, 180)), 0, 360, 255, -1)
    color = rng.uniform(0, 255, 3)
    alpha = cv.GaussianBlur(mask, (5, 5), 0)[..., None] * (rng.uniform(0.3, 1) / 255)
    return (image * (1 - alpha) + color * alpha).astype(np.uint8), mask > 0


def examples(reference, images, seed, *, paired=False, hard_pairs=False):
    """Optionally place a second edit at an unusually strong healthy response."""
    if hard_pairs and not paired:
        raise ValueError("Hard pairs require paired training")
    hard_rng = np.random.default_rng([seed, 1])
    rng = np.random.default_rng(seed)
    rows = []
    for image in images:
        inputs = reference.inputs(image)
        normal = inputs.reshape(-1, inputs.shape[-1])
        hard = np.argpartition(normal[:, -3], -128)[-128:]
        edited, mask = altered(image, rng)
        positives = reference.inputs(edited)[mask]
        ordinary = normal[rng.integers(len(normal), size=128)]
        selected = rng.integers(len(positives), size=256)
        if paired:
            # Match negative locations to prevent the local scale from revealing the class.
            healthy = normal[mask.ravel()][selected]
        else:
            healthy = np.vstack([normal[hard], ordinary])
        changed = positives[selected]
        if hard_pairs:
            y, x = divmod(int(hard_rng.choice(hard)), image.shape[1])
            second, region = altered(image, hard_rng, center=(x, y))
            pixels = np.flatnonzero(region)
            # Sample matched pairs preferentially from the largest healthy responses.
            strength = normal[pixels, -3]
            count = min(32, len(pixels))
            strongest = pixels[np.argpartition(strength, -count)[-count:]]
            indices = hard_rng.choice(strongest, size=128)
            healthy[128:] = normal[indices]
            changed[128:] = reference.inputs(second).reshape(normal.shape)[indices]
        rows.append(np.vstack([healthy, changed]))
    return torch.from_numpy(np.stack(rows))


def transfer(sources, target, seed):
    """Exclude the entire target collection from gradient updates."""
    train = torch.cat([rows for key, rows in sources.items() if key != target])
    y = torch.arange(train.size(1)) >= train.size(1) // 2
    labels = y.expand(train.size(0), -1).reshape(-1).float()
    x = train.flatten(0, 1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.size(-1), 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(400):
            idx = torch.randint(len(x), (512,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x[idx]).flatten(), labels[idx]
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


@torch.no_grad()
def scores(x, net):
    direct = x[:, :, -3].copy()
    learned = net(torch.from_numpy(x)).squeeze(-1).numpy()
    return direct, cv.blur(learned, (3, 3))
