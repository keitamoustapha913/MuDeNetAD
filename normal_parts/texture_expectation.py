"""Predict local roughness and its uncertainty from normal patch surroundings."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from .data import read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def features(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    detail = cv.absdiff(gray, cv.blur(gray, (7, 7)))
    texture = cv.blur(detail.astype("f"), (17, 17))[::4, ::4]
    bgr = cv.blur(image, (39, 39))[::4, ::4].astype("f")
    y, x = np.indices(texture.shape, dtype="f")
    return np.dstack((bgr / 20, x / 8, y / 8, texture))


def distribution(net, rows):
    mu, raw = net(rows[..., :5] / 5 - 1).unbind(-1)
    return mu, 0.06 + nn.functional.softplus(raw)


@torch.random.fork_rng(devices=[])
def fit(arr, seed, steps=1600):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(5, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 2)
    )
    train = torch.from_numpy(arr.reshape(-1, 6))
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    for _ in range(steps):
        rows = train[torch.randint(len(train), (1024,))]
        mu, sigma = distribution(net, rows)
        loss = (0.5 * ((mu - rows[:, 5].log1p()) / sigma) ** 2 + sigma.log()).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def residual(net, a):
    texture = np.log1p(a[:, :, 5])
    if net is not None:
        mu, sigma = distribution(net, torch.from_numpy(a))
        texture = (texture - mu.numpy()) / sigma.numpy()
    return cv.blur(texture, (3, 3))


class Reference:
    def __init__(self, net, train):
        self.net = net
        errors = np.stack([residual(net, a) for a in train])
        self.mean = errors.mean(0)
        self.scale = errors.std(0).clip(0.4 if net is not None else 0.08)

    def score(self, a):
        if a.shape[:2] != self.mean.shape:
            raise ValueError("Inconsistent patch grid")
        return cv.blur((residual(self.net, a) - self.mean) / self.scale, (5, 5))


def segment(field, shape):
    y, x = np.indices(shape, dtype=np.float32) / 4
    z = cv.remap(field, x, y, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    return tuple(z > max(2.5, float(z.max()) * r) for r in (0.65, 0.38))


def collect(root):
    train = np.stack([features(read(p)) for p in sorted(root.glob("train/good/*.png"))])
    models = {"raw": Reference(None, train)}
    for seed in (42, 7):
        models[str(seed)] = Reference(fit(train, seed), train)
    del train
    valid = [features(read(p)) for p in sorted(root.glob("validation/good/*.png"))]
    records = {
        k: {
            "limit": max(0.0, max(float(m.score(a).max()) for a in valid)),
            "images": {},
        }
        for k, m in models.items()
    }
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            a = features(im)
            for k, model in models.items():
                field = model.score(a)
                peak = float(field.max())
                if peak <= records[k]["limit"]:
                    continue
                masks = segment(field, im.shape[:2])
                truth = (
                    np.zeros_like(masks[0])
                    if group == "good"
                    else load_mask(root, group, path, im.shape[:2])
                )
                records[k]["images"][group + "/" + path.stem] = [
                    peak,
                    int(truth.sum()),
                    [count(m, truth)[1:] for m in masks],
                ]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
