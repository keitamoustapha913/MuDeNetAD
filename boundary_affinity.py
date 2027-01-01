"""Learn local membership from the colors on each side of an imperfect mask."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from normal_parts.data import read


def band(mask):
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
    return cv.morphologyEx(mask.astype("B"), cv.MORPH_GRADIENT, kernel) > 0


def features(image, mask, idx):
    color = image.astype("f") / 64
    parts = [mask[idx, None].astype("f")]
    for sigma in (2, 5, 10):

        def blur(v, s=sigma):
            return cv.GaussianBlur(v, (0, 0), s)

        m = mask.astype("f")
        area = blur(m)[idx, None]
        total = blur(color)[idx]
        inside = blur(color * m[..., None])[idx]
        fg = inside / area.clip(0.0001)
        bg = (total - inside) / (1 - area).clip(0.0001)
        parts.extend([area, abs(color[idx] - fg), abs(color[idx] - bg), abs(fg - bg)])
    return np.concatenate(parts, axis=1)


def simulate(patch, rng):
    mask = np.zeros(patch.shape[:2], "B")
    center = tuple(rng.integers(20, 44, 2).tolist())
    axes = tuple(rng.integers(4, 22, 2).tolist())
    cv.ellipse(mask, center, axes, int(rng.integers(180)), 0, 360, 1, -1)
    target = mask.astype(bool)
    mode = rng.integers(4)
    radius = int(rng.integers(1, 4))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    if mode == 0:
        prompt = cv.erode(mask, kernel) > 0
    elif mode == 1:
        prompt = cv.dilate(mask, kernel) > 0
    elif mode == 2:
        prompt = np.roll(target, rng.integers(-3, 4, 2), axis=(0, 1))
    else:
        prompt = target
    if not prompt.any():
        prompt = target
    alpha = cv.GaussianBlur(mask.astype("f"), (5, 5), rng.uniform(0.3, 1.4))[..., None]
    pigment = (
        rng.uniform(0, 255, 3)
        if rng.random() < 0.5
        else patch + rng.uniform(-100, 100, 3)
    )
    im = np.uint8(
        np.clip(patch + alpha * rng.uniform(0.4, 1) * (pigment - patch), 0, 255)
    )
    if rng.random() < 0.25:
        im, target = patch, prompt
    return im, prompt, target


def sample(patch, rng):
    im, prompt, target = simulate(patch, rng)
    y, x = np.nonzero(band(prompt))
    ids = rng.integers(len(y), size=96)
    idx = np.zeros_like(prompt)
    idx[y[ids], x[ids]] = True
    return features(im, prompt, idx), target[idx]


def examples(roots, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for root in roots:
        paths = sorted((root / "train/good").glob("*.png"))
        for i in rng.permutation(len(paths))[:48]:
            image = read(paths[i])
            for _ in range(6):
                y, x = [rng.integers(s - 63) for s in image.shape[:2]]
                rows.append(sample(image[y : y + 64, x : x + 64], rng))
    return tuple(map(np.concatenate, zip(*rows, strict=True)))


@torch.random.fork_rng(devices=[])
def train(rows, seed, steps=700):
    torch.manual_seed(seed)
    x, y = [torch.from_numpy(a).float() for a in rows]
    net = nn.Sequential(
        nn.Linear(x.shape[1], 48),
        nn.SiLU(),
        nn.Linear(48, 24),
        nn.SiLU(),
        nn.Linear(24, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        ids = torch.randint(len(x), (1024,))
        loss = nn.functional.binary_cross_entropy_with_logits(net(x[ids])[:, 0], y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def proposals(
    net, image, prior, *, methods=("add", "trim", "both", "confident", "strict")
):
    idx = band(prior)
    if not idx.any():
        return dict.fromkeys(methods, prior)
    x, y, w, h = cv.boundingRect(idx.astype("B"))
    box = np.s_[max(0, y - 40) : y + h + 40, max(0, x - 40) : x + w + 40]
    z = features(image[box], prior[box], idx[box])
    prob = net(torch.from_numpy(z))[:, 0].sigmoid().numpy()
    original = prior[idx]
    choices = {}
    for name in methods:
        result = prior.copy()
        level = {
            "confident": 0.8,
            "strict": 0.95,
            "trim80": 0.8,
            "trim95": 0.95,
            "trim99": 0.99,
        }.get(name, 0.5)
        new = original.copy()
        if not name.startswith("trim"):
            new |= prob > level
        if name != "add":
            new &= prob >= 1 - level
        result[idx] = new
        choices[name] = result if result.any() else prior
    return choices
