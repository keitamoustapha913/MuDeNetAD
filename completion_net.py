"""Learn to extend a partial mask using local appearance on healthy image crops."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from normal_parts.data import read

SIDE = 40


def examples(roots, split, seed, limit):
    rng = np.random.default_rng(seed)
    patches = []
    for root in roots:
        paths = sorted((root / split / "good").glob("*.png"))
        if not paths:
            raise ValueError("Missing normal photographs")
        for i in rng.permutation(len(paths))[:limit]:
            im = read(paths[i])
            for _ in range(6):
                d = int(rng.integers(40, 161))
                y, x = [rng.integers(0, s - d + 1) for s in im.shape[:2]]
                patches.append(
                    cv.resize(
                        im[y : y + d, x : x + d],
                        (SIDE, SIDE),
                        interpolation=cv.INTER_AREA,
                    )
                )
    return np.stack(patches)


def simulate(patch, rng):
    mask = np.zeros((SIDE, SIDE), np.uint8)
    center = tuple(rng.integers(15, 26, 2).tolist())
    axes = tuple(rng.integers(4, 14, 2).tolist())
    cv.ellipse(mask, center, axes, rng.integers(180).item(), 0, 360, 1, -1)
    target = mask.astype(bool)
    mode = rng.integers(4)
    if mode == 0:
        prompt = target.copy()
    elif mode == 1:
        prompt = cv.erode(mask, np.ones((5, 5), "B")).astype(bool)
    else:
        y, x = np.indices(mask.shape)
        angle = rng.uniform(-np.pi, np.pi)
        prompt = target & (
            (x - center[0]) * np.sin(angle) + (y - center[1]) * np.cos(angle)
            <= rng.uniform(-1, 4)
        )
    alpha = cv.GaussianBlur(mask.astype("f"), (5, 5), rng.uniform(0.3, 1.3))[..., None]
    color = rng.uniform(0, 255, 3)
    shifted = patch + rng.uniform(-100, 100, 3)
    painted = shifted if rng.random() < 0.5 else color
    im = patch + alpha * rng.uniform(0.35, 1) * (painted - patch)
    return np.clip(im, 0, 255).astype("B"), prompt, target


def features(im, mask):
    color = im.astype("f") / 64
    reference = color[mask].mean(0)
    return np.concatenate(
        [color - reference, mask[..., None].astype("f")], axis=-1
    ).transpose(2, 0, 1)


class MaskOnly(nn.Module):
    def forward(self, x):
        out = x.clone()
        out[:, :3] = 0
        return out


def training_batch(patches, rng, healthy_pairs):
    originals = patches[rng.integers(len(patches), size=12)]
    batch = [simulate(patch, rng) for patch in originals]
    if healthy_pairs:
        # Keep identical prompts while removing all evidence of the painted mark.
        batch += [
            (patch, prompt, prompt)
            for patch, (_, prompt, _) in zip(originals, batch, strict=True)
        ]
    return batch


@torch.random.fork_rng(devices=[])
def train(patches, seed, steps=400, *, geometry_only=False, healthy_pairs=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    layers = []
    for i, d in enumerate([1, 2, 4, 2, 1]):
        layers.extend(
            [nn.Conv2d(4 if i == 0 else 12, 12, 3, padding=d, dilation=d), nn.SiLU()]
        )
    net = nn.Sequential(*layers, nn.Conv2d(12, 1, 1))
    if geometry_only:
        net = nn.Sequential(MaskOnly(), net)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        batch = training_batch(patches, rng, healthy_pairs)
        x = torch.from_numpy(np.stack([features(im, m) for im, m, _ in batch]))
        y = torch.from_numpy(np.stack([t for _, _, t in batch])).float()
        logits = net(x)[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, y, reduction="none"
        )
        loss = (loss * (1 - x[:, 3])).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval()


def window(prior):
    if not prior.any():
        return None
    x, y, w, h = cv.boundingRect(prior.astype("B"))
    side = max(16, round(np.sqrt(prior.sum()) * 3.5))
    if max(w, h) > side or side > min(prior.shape[:2]):
        return None
    x = max(0, min(prior.shape[1] - side, x + (w - side) // 2))
    y = max(0, min(prior.shape[0] - side, y + (h - side) // 2))
    box = np.s_[y : y + side, x : x + side]
    return box, side


@torch.no_grad()
def proposals(net, image, prior, *, references=()):
    keys = ("dilate", "half", "strict")
    if len(references):
        keys += ("median", "maximum")
        if any(im.shape != image.shape for im in references):
            raise ValueError("Mismatched healthy grid")
    region = window(prior)
    if region is None:
        return {key: prior for key in keys}
    box, side = region
    im = cv.resize(image[box], (SIDE, SIDE), interpolation=cv.INTER_AREA)
    mask = (
        cv.resize(prior[box].astype("f"), (SIDE, SIDE), interpolation=cv.INTER_AREA)
        > 0.25
    )
    if not mask.any():
        return {key: prior for key in keys}
    prob = net(torch.from_numpy(features(im, mask))[None])[0, 0].sigmoid().numpy()
    enlarged = cv.resize(prob, (side, side))
    out = {}
    radius = max(1, round(side / SIDE))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    out["dilate"] = cv.dilate(prior.astype("B"), kernel).astype(bool)
    limits = {"half": 0.5, "strict": 0.9}
    if len(references):
        crops = [
            cv.resize(ref[box], (SIDE, SIDE), interpolation=cv.INTER_AREA)
            for ref in references
        ]
        batch = torch.from_numpy(np.stack([features(c, mask) for c in crops]))
        reference_scores = net(batch)[:, 0].sigmoid().numpy()
        fields = np.stack(
            [cv.resize(score, (side, side)) for score in reference_scores]
        )
        limits["median"] = np.maximum(0.5, np.median(fields, axis=0))
        limits["maximum"] = np.maximum(0.5, fields.max(axis=0))
    for key, t in limits.items():
        _, labels = cv.connectedComponents(np.uint8(prior[box] | (enlarged > t)))
        result = prior.copy()
        result[box] = np.isin(labels, np.unique(labels[prior[box]]))
        out[key] = result
    return out
