"""Learn where normal surfaces lose texture under simulated occlusion."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def texture(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    avg = cv.blur(gray, (33, 33))
    sd = np.sqrt(np.maximum(0, cv.blur(gray**2, (33, 33)) - avg**2))
    return np.log1p(np.stack([sd, avg], -1)[::4, ::4])


def features(values, center, spread):
    return np.concatenate([values, center, (center - values) / spread], axis=-1)


def fit(samples, seed):
    stack = np.stack(samples)
    center = np.median(stack, 0)
    spread = np.maximum(0.12, 1.4826 * np.median(np.abs(stack - center), 0))
    rng = np.random.default_rng(seed)
    i, y, x = [rng.integers(d, size=65536) for d in stack.shape[:3]]
    original = stack[i, y, x]
    scale = rng.uniform(0.25, 0.65, (len(i), 1)).astype("f")
    reduced = np.log1p(np.expm1(original) * scale)
    reduced[:, -1] = np.log1p(
        np.expm1(original[:, -1]) * rng.uniform(0.45, 0.95, len(i))
    )
    data = torch.from_numpy(
        np.stack([features(v, center[y, x], spread[y, x]) for v in (original, reduced)])
    )
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(data.size(-1), 24),
            nn.SiLU(),
            nn.Linear(24, 12),
            nn.SiLU(),
            nn.Linear(12, 1),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
        for _ in range(6):
            for batch in data.split(512, dim=1):
                logits = model(batch)
                loss = (
                    nn.functional.softplus(logits[0]).mean()
                    + nn.functional.softplus(-logits[1]).mean()
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
    return center, spread, model.eval()


@torch.no_grad()
def propose(image, state):
    center, spread, model = state
    x = features(texture(image), center, spread)
    confidence = model(torch.from_numpy(x)).squeeze(-1).numpy()
    hot = (confidence > 3).astype("uint8")
    mask = cv.morphologyEx(hot, cv.MORPH_CLOSE, np.ones((3, 3), "uint8"))
    count, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    if count == 1:
        return [0, 0, 0, 0], np.zeros(image.shape[:2], bool)
    idx = 1 + stats[1:, -1].argmax()
    blob = labels == idx
    area = int(blob.sum())
    full = cv.resize(
        blob.astype("uint8"), image.shape[1::-1], interpolation=cv.INTER_NEAREST
    )
    relative = np.mean(
        center[..., 0][blob, None] > np.quantile(center[..., 0], np.linspace(0, 1, 101))
    )
    concentration = area / mask.sum()
    retention = np.median(
        np.expm1(x[..., 0][blob]) / np.maximum(1, np.expm1(center[..., 0][blob]))
    )
    return [area, float(relative), float(concentration), float(retention)], cv.dilate(
        full, np.ones((23, 23), "uint8")
    ).astype(bool)
