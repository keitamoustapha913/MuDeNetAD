"""Learn a shared patch-to-template comparison from ranked healthy examples."""

import sys
from pathlib import Path

import cv2 as cv
import torch
from torch import nn
from torch.nn import functional as F

from . import shared_occurrences as occ
from .shared_occurrences_report import evaluate


def resize(x):
    return F.interpolate(x, size=(11, 11), mode="bilinear", align_corners=False)


def examples(images, pattern, n):
    _, points = occ.raw(images, pattern)
    crops = occ.crop(images, points, pattern.shape[-1])
    data = resize(crops.flatten(0, 1)[:, None]).reshape(*points.shape[:2], 121)
    return (
        data[:, :n].reshape(-1, 121),
        data[:, n:].reshape(-1, 121),
        resize(pattern).flatten(),
    )


@torch.random.fork_rng(devices=[])
def learn(groups, seed, steps=400, interaction=False):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(242, 48), nn.SiLU(), nn.Linear(48, 1))
    net.interaction = interaction
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.005)
    for step in range(steps):
        batches = []
        for pos, neg, key in groups:
            samples = torch.cat([v[torch.randint(len(v), (32,))] for v in (pos, neg)])
            rotated = samples.reshape(-1, 11, 11).rot90(step % 4, (-1, -2)).flatten(1)
            if interaction:
                centered = rotated - rotated.mean(1, keepdim=True)
                batches.append(torch.cat([centered, centered * key * 11], 1))
            else:
                batches.append(torch.cat([rotated, key.expand(64, -1)], 1))
        positive, negative = net(torch.stack(batches)).chunk(2, dim=1)
        loss = (F.softplus(-positive) + F.softplus(negative)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval()


@torch.no_grad()
def detector(net, pattern):
    """Fold linear resampling and the constant template input into a convolution."""
    k = pattern.shape[-1]
    basis = resize(torch.eye(k * k).reshape(-1, 1, k, k)).flatten(1)
    pixels, key = net[0].weight.chunk(2, dim=1)
    conv = nn.Conv2d(1, len(pixels), k)
    template = resize(pattern).flatten()
    if net.interaction:
        pixels = pixels + key * template * 11
        pixels = pixels - pixels.mean(1, keepdim=True)
        conv.bias.copy_(net[0].bias)
    else:
        conv.bias.copy_(net[0].bias + key @ template)
    conv.weight.copy_((pixels @ basis.T).reshape_as(conv.weight))
    out = nn.Conv2d(len(pixels), 1, 1)
    out.weight.copy_(net[2].weight[:, :, None, None])
    out.bias.copy_(net[2].bias)
    return nn.Sequential(conv, net[1], out).eval()


def run(roots, seeds=(42, 7)):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Expected five different collections")
    train = [occ.gray(sorted(r.glob("train/good/*.png"))[:96]) for r in roots]
    patterns = [occ.discover(x)[1:] for x in train]
    groups = [examples(x, w, n) for x, (w, n) in zip(train, patterns, strict=True)]
    shared = {seed: learn(groups, seed) for seed in seeds}
    paired = {seed: learn(groups, seed, interaction=True) for seed in seeds}
    for i, root in enumerate(roots):
        w, n = patterns[i]
        k = w.shape[-1]
        valid = occ.gray(sorted(root.glob("validation/good/*.png")))
        paths = sorted(root.glob("test/*/*.png"))
        test = None
        for seed in seeds:
            models = {
                "paired": paired[seed],
                "transfer": learn(groups[:i] + groups[i + 1 :], seed, interaction=True),
                "shared": shared[seed],
                "local": learn([groups[i]], seed),
                "excluded": learn(groups[:i] + groups[i + 1 :], seed),
            }
            for name, model in models.items():
                net = detector(model, w)
                a, pts = occ.scan(train[i], net, k)
                b, _ = occ.scan(valid, net, k)
                threshold = occ.count(a, n)
                counts = [int(((s > threshold).sum(1) == n).sum()) for s in (a, b)]
                prefix = f"{root.name} {seed} {name} {n} {counts[0]} {counts[1]}"
                if not occ.stable(a, b, n):
                    yield prefix + " inactive"
                    continue
                if test is None:
                    test = occ.gray(paths)
                c, centers = occ.scan(test, net, k)
                yield prefix + " " + evaluate(paths, a, pts, n, k, c, centers)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[1:]))):
        print(line, flush=True)
