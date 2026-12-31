"""Learn whether a long outline is a shorter part touching a compact one."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from . import extent_sets as ext
from .data import read
from .length_alignment import render
from .length_completion import contexts, learn
from .length_continuity import prepare, select
from .logical_scan_check import count
from .role_vacancy_check import GROUPS

MODES = ("plain", "shuffled", "contact")


def geometry(sizes):
    # Invert the sampling grid in length_alignment.crop.
    diff = np.ptp(sizes) / min(sizes)
    start = round(1.1 * 59 / 1.75)
    w = round(diff * 59 / 1.75)
    h = 2 * round(diff * 8 / 0.6) + 1
    pad = round(w / 4)
    if w < 6 or h > 17 or start + w + pad > 60:
        return None
    return h, w, start, slice(start - pad - 1, start + w + pad)


def compact(im, span, h, w):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    for level in range(64, 201, 24):
        contours = cv.findContours(
            (gray > level).astype("B"), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE
        )[0]
        for c in contours:
            x, y, a, b = cv.boundingRect(c)
            if min(a, b) > 0.75 * span and max(a, b) < 1.25 * span:
                yield cv.resize(
                    gray[y : y + b, x : x + a], (w, h), interpolation=cv.INTER_AREA
                )


def normalize(images):
    return torch.tensor(np.stack(images), dtype=torch.float32) / 128 - 1


@torch.random.fork_rng(devices=[])
def train(x, bank, geometry, seed, mode):
    if mode not in MODES:
        raise ValueError("Unknown contact control")
    h, w, start, window = geometry
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(1, 8, 3, 1, 1),
        nn.SiLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, 1, 1),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d((3, 8)),
        nn.Flatten(),
        nn.Linear(16 * 3 * 8, 2),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    # Keep batch sampling and noise identical across control arms.
    rng = torch.Generator().manual_seed(seed)
    for _ in range(160):
        y = torch.randint(2, (64,))
        z = x[torch.randint(len(x), (64,)), y]
        q = bank[torch.randint(len(bank), (64,))]
        a = torch.randint(18 - h, (1,)).item()
        b = start + torch.randint(5, (1,)).item() - 2
        if mode == "shuffled":
            q = q.flatten(1)[:, torch.randperm(h * w, generator=rng)].reshape(-1, h, w)
        idx = (y == 0) & (torch.rand(64) < 0.5)
        if mode != "plain":
            z[idx, a : a + h, b : b + w] = q[idx]
        patches = z[:, None, :, window]
        loss = nn.functional.cross_entropy(
            net(patches + torch.randn_like(patches) * 0.06), y
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def score(models, patches, window):
    logits = torch.stack([net(patches[:, None, :, window]) for net in models], 1)
    return (logits[:, :, 0] - logits[:, :, 1]).numpy()


def collect(root):
    data = prepare(root)
    if data is None:
        return None
    images, rows, sizes, sets, reference, span = data
    shape = geometry(sizes)
    if shape is None:
        return None
    h, w, _, window = shape
    parts = [q for im in images for q in compact(im, np.ptp(sizes), h, w)]
    if len(parts) < 12:
        return None
    bank = normalize(parts)
    pairs = []
    for im, r in zip(images, rows, strict=True):
        choice = select(im, r, sizes, reference)
        if choice is not None:
            pairs.append(np.stack([pose[-1] for pose in choice[0]]))
    if len(pairs) < 12:
        return None
    x = normalize(pairs)

    def locate(im):
        result = select(im, ext.proposals(im, min_ratio=1.65), sizes, reference)
        return None if result is None else result[0]

    val = []
    for path in sorted(root.glob("validation/good/*.png")):
        pair = locate(read(path))
        if pair is not None:
            val.append(pair[1][-1])
    if not val:
        return None
    healthy = torch.cat([x[:, 1], normalize(val)])
    records = {"training": len(x), "validation": len(val), "components": len(bank)}
    models = {}
    labels = [0, 0]
    context, _ = contexts(labels, len(sizes))
    for seed in (42, 7):
        model = learn(sets, len(sizes), seed)
        if model is None or model[1] != len(labels):
            return None
        targets = model[0](context).argmax(1).tolist()
        nets = [train(x, bank, shape, seed, mode) for mode in MODES]
        limits = score(nets, healthy, window).max(0)
        models[str(seed)] = (targets, nets, limits)
        records[str(seed)] = {
            "targets": targets,
            "limits": limits.tolist(),
            "images": {},
        }
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            pair = locate(im)
            if pair is None:
                continue
            patch = normalize([pair[1][-1]])
            for key, (targets, nets, limits) in models.items():
                scores = score(nets, patch, window)[0]
                if labels == targets or not np.any(scores > limits):
                    continue
                pred = render(pair, sizes, labels, targets, span, im.shape[:2])
                truth = (
                    np.zeros_like(pred)
                    if group == "good"
                    else load_mask(root, group, path, im.shape[:2])
                )
                records[key]["images"][group + "/" + path.stem] = [
                    scores.tolist(),
                    *count(pred, truth),
                ]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
