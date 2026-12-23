"""Learn a spatial residual classifier using only perturbations of good views."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def blur(image, n):
    return cv.blur(image, (n, n))


def features(im, center, scale):
    delta = im.astype("f") - center
    # Mean shifts in colour and luminance, normalized by normal variation.
    chroma = delta - delta.mean(2, keepdims=True)
    z = np.abs(delta) / (scale + 5)
    planes = [
        z.mean(2),
        np.max(abs(chroma), 2) / (scale.mean(2) + 6),
        abs(delta).mean(2) / 24,
        abs(chroma).mean(2) / 12,
    ]
    base = np.stack(planes, axis=2)
    extra = [scale.mean(2) / 20, center.mean(2) / 180]
    return np.concatenate(
        [blur(base, k) for k in [3, 11, 29, 55]] + [np.stack(extra, axis=2)], axis=2
    )


def synthesize(im, rng):
    # Local pseudo-defects cover a range of areas, hues, depths and edge softness.
    h, w = im.shape[:2]
    mask = np.zeros((h, w), "f")
    p = (w // 2, h // 2)
    radii = tuple(rng.integers(6, max(7, min(w, h) // 2), 2).tolist())
    cv.ellipse(mask, p, radii, rng.uniform(0, 180), 0, 360, 1, -1)
    alpha = cv.GaussianBlur(mask, (0, 0), rng.uniform(0.5, 7))[:, :, None]
    rgb = rng.uniform(0, 255, 3).astype("f")
    if rng.random() < 0.5:
        defect = im.astype("f") + rng.normal(0, 50, 3).astype("f")
    else:
        defect = im * 0.15 + rgb * 0.85
    return np.uint8(np.clip(im + alpha * (defect - im), 0, 255)), mask


class PixelNet(nn.Sequential):
    @classmethod
    def fit(cls, images, labels, centers, scales, valid, seed=42):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        examples = []
        targets = []
        h, w = valid.shape
        ys, xs = np.where(valid)
        side = min(h, w, 144)
        for i in range(650):
            j = rng.integers(len(images))
            k = labels[j]
            n = rng.integers(len(ys))
            y = int(np.clip(ys[n] - side // 2, 0, h - side))
            x = int(np.clip(xs[n] - side // 2, 0, w - side))
            window = np.s_[y : y + side, x : x + side]
            altered, mask = synthesize(images[j][window], rng)
            data = features(altered, centers[k][window], scales[k][window])
            inside = valid[window]
            for state in [0, 1]:
                points = np.flatnonzero(inside & (mask == state))
                if not len(points):
                    continue
                idx = rng.choice(points, 128)
                examples.append(data.reshape(-1, data.shape[-1])[idx])
                targets.append(np.full(len(idx), state, dtype="f"))
        samples = torch.from_numpy(np.concatenate(examples)).float()
        truth = torch.from_numpy(np.concatenate(targets))
        model = cls(
            nn.Linear(samples.shape[1], 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.005)
        for _ in range(800):
            idx = torch.randint(len(samples), (1024,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(samples[idx]).flatten(), truth[idx]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()

    @torch.no_grad()
    def score(self, im, center, scale):
        inputs = features(im, center, scale)
        return torch.sigmoid(self(torch.from_numpy(inputs).float())).numpy()[:, :, 0]
