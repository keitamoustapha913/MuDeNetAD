"""Review local color warnings with texture evidence and simulated tint masks."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_shade import bins, extend, features


def channels(image, ref):
    b, g, r = cv.split(cv.blur(image, (3, 3)).astype("f"))
    return np.stack([np.log1p(ref[bins(image)]), (b - r) / 25, (g - (b + r) / 2) / 20])


def patches(train, ref, seed, count=768, side=64, fade=False):
    rng = np.random.default_rng(seed)
    edges = np.random.default_rng([seed, 1])
    xs = []
    ys = []
    for _ in range(count):
        im = train[rng.integers(len(train))]
        y, x = rng.integers(np.array(im.shape[:2]) - side + 1)
        patch = im[y : y + side, x : x + side]
        mask = np.zeros((side, side), "B")
        if rng.random() < 0.85:
            center = tuple(rng.integers(side // 4, 3 * side // 4, 2).tolist())
            axes = tuple(rng.integers(4, side // 2, 2).tolist())
            cv.ellipse(mask, center, axes, float(rng.uniform(0, 180)), 0, 360, 1, -1)
        shift = rng.normal(size=3)
        shift *= rng.uniform(10, 55) / np.linalg.norm(shift)
        alpha = mask
        if fade:
            alpha = np.minimum(
                cv.distanceTransform(mask, cv.DIST_L2, 5) / edges.uniform(1, 12), 1
            )
        edited = np.clip(patch + alpha[:, :, None] * shift, 0, 255).astype("B")
        xs.append(channels(edited, ref))
        ys.append(mask)
    return torch.tensor(np.stack(xs)), torch.tensor(np.stack(ys)).float()[:, None]


@torch.random.fork_rng(devices=[])
def fit(train, ref, seed, steps=250, fade=False):
    torch.manual_seed(seed)
    x, y = patches(train, ref, seed, fade=fade)
    net = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(8, 8, 3, dilation=2, padding=2),
        nn.SiLU(),
        nn.Conv2d(8, 8, 3, dilation=4, padding=4),
        nn.SiLU(),
        nn.Conv2d(8, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for step in range(steps):
        ids = torch.randint(len(x), (16,))
        pred = net(x[ids].rot90(step % 4, (-1, -2)))
        target = y[ids].rot90(step % 4, (-1, -2))
        loss = nn.functional.binary_cross_entropy_with_logits(pred, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.requires_grad_(False)


@torch.no_grad()
def rank(image, candidates, model):
    best = (0.0, None)
    for row in candidates:
        if row[0] < 50:
            continue
        confidence = float(model(torch.tensor(features(row, image))).sigmoid()[0])
        score = float(row[1]) * confidence
        if score > best[0]:
            best = (score, row)
    return best


def detail(image, group):
    x, y = group[2].T
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    return float(abs(gray - cv.GaussianBlur(gray, (0, 0), 1))[y, x].mean())


@torch.no_grad()
def segment(image, group, ref, net):
    x, y = group[2].T
    top, left = np.maximum([y.min() - 16, x.min() - 16], 0)
    cut = np.s_[top : y.max() + 17, left : x.max() + 17]
    tensor = torch.tensor(channels(image[cut], ref))[None]
    pred = net(tensor)[0, 0].numpy() > 0
    _, lab = cv.connectedComponents(pred.astype("B"))
    ids = np.unique(lab[y - top, x - left])
    mask = np.zeros(image.shape[:2], bool)
    mask[cut] = np.isin(lab, ids[ids > 0])
    return mask


def agrees(old, new):
    return 2 * (old & new).sum() >= (old | new).sum()


def evaluate_group(image, candidates, model, depth, width):
    strength, group = rank(image, candidates, model)
    if group is None:
        return 0.0, 0.0, None
    x, y = group[2].T
    weighted = (
        strength * detail(image, group) if np.median(depth[y, x]) > width else 0.0
    )
    return strength, weighted, group


def review(measurements, held, prior, read, ref, nets):
    color = max(item[0] for item in measurements[:held])
    texture = max(item[1] for item in measurements[:held])
    outputs = {k: list(prior) for k in ("prior", "color", "joint", *nets)}
    for i, (signal, weighted, group) in enumerate(measurements[held:]):
        if group is None or signal <= color or weighted <= 0:
            continue
        old = prior[i]
        classic = extend(np.zeros_like(old), group)
        if agrees(old, classic):
            continue
        outputs["color"][i] = classic
        if weighted <= texture:
            continue
        outputs["joint"][i] = classic
        im = read(i)
        for name, net in nets.items():
            mask = segment(im, group, ref, net)
            if mask.any():
                outputs[name][i] = mask
    if "faded" in nets:
        outputs["combined"] = [
            classic | learned if learned is not old else classic
            for old, classic, learned in zip(
                prior, outputs["joint"], outputs["faded"], strict=True
            )
        ]
    return outputs
