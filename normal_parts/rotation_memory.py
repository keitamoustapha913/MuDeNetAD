"""Learn patch identity across rotations, then retrieve normal visual neighbors."""

import json
import lzma
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import load_normals, read
from .independent_results import SEEDS
from .warning_cache import paths, unpack


def crop(im, y, x, angle):
    m = cv.getRotationMatrix2D((float(x), float(y)), float(angle), 0.5)
    m[:, 2] += [15.5 - x, 15.5 - y]
    return cv.warpAffine(im, m, (32, 32), borderMode=cv.BORDER_REFLECT)


def samples(images, n, rng, paired=False):
    points = rng.integers(images.shape[:3], size=(n, 3))
    return np.stack(
        [
            crop(images[k], y, x, angle)
            for angles in (
                [rng.uniform(0, 360, n), rng.uniform(0, 360, n)]
                if paired
                else [np.zeros(n)]
            )
            for (k, y, x), angle in zip(points, angles, strict=True)
        ]
    )


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 3
        for out in (16, 24, 48, 64):
            layers.extend(
                [
                    nn.Conv2d(channels, out, 3, 2, 1, bias=False),
                    nn.BatchNorm2d(out),
                    nn.SiLU(),
                ]
            )
            channels = out
        self.body = nn.Sequential(*layers, nn.Flatten(), nn.Linear(256, 32))

    def forward(self, crops):
        x = torch.from_numpy(crops).permute(0, 3, 1, 2).float() / 128 - 1
        return F.normalize(self.body(x), dim=1)

    @classmethod
    def learn(cls, train, rng, seed, steps=1600):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = cls().to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.parameters(), lr=0.002)
        for step in range(steps):
            if step == steps * 4 // 5:
                opt.param_groups[0]["lr"] = 0.0004
            a, b = model(samples(train, 64, rng, True)).chunk(2)
            logits = (a @ b.T) / 0.08
            labels = torch.arange(len(a))
            loss = (
                F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
            ) / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()


@torch.no_grad()
def embed(model, crops):
    return torch.cat([model(crops[i : i + 256]) for i in range(0, len(crops), 256)])


def distances(features, bank):
    return torch.cat([1 - (x @ bank.T).amax(1) for x in features.split(256)]).numpy()


def evidence(im, masks, model, bank, limits):
    points = np.argwhere(np.logical_or.reduce(masks)[::8, ::8]) * 8
    if not len(points):
        return [None] * len(masks)
    values = distances(
        embed(model, np.stack([crop(im, y, x, 0) for y, x in points])), bank
    )
    rows = []
    for mask in masks:
        v = values[mask[tuple(points.T)]]
        if len(v):
            rows.append([len(v), *[int((v > t).sum()) for t in limits]])
        else:
            rows.append(None)
    return rows


def run(root, main, extra, second, seed):
    rng = np.random.default_rng(seed)
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    model = Encoder.learn(train, rng, seed)
    bank = embed(model, samples(train, 32768, rng))
    held = distances(embed(model, samples(val, 16384, rng)), bank)
    limits = np.quantile(held, [0.9, 0.99, 0.999])
    a, b = embed(model, samples(val, 512, rng, True)).chunk(2)
    same = (a @ b.T).argmax(1) == torch.arange(len(a))
    result = {}
    with ExitStack() as stack:
        streams = [
            stack.enter_context(
                lzma.open(
                    (second if i >= 6 else main if i < 2 else extra) / f"{s}.bin.xz",
                    "rb",
                )
            )
            for i, s in enumerate(SEEDS)
        ]
        for path in paths(root):
            im = read(path)
            shape = im.shape[:2]
            masks = [
                unpack(f.read((int(np.prod(shape)) + 7) // 8), shape) for f in streams
            ]
            result[path.parent.name + "/" + path.stem] = evidence(
                im, masks, model, bank, limits
            )
        if any(f.read(1) for f in streams):
            raise ValueError("Trailing masks")
    return {"limits": limits.tolist(), "retrieved": int(same.sum()), "images": result}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    data = run(*map(Path, sys.argv[2:]), seed)
    with lzma.open(f"normal_parts_rotation_memory_{seed}.json.xz", "xt") as f:
        json.dump(data, f, allow_nan=False)
