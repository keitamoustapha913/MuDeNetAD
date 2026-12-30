"""Recover incomplete foreground masks using corrupted normal component masks."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from .logical_scan_check import count
from .mobile_counts import gray
from .mobile_support import envelope, residual
from .mobile_surround import color, fit_geometry, match, occupied, train_inventory
from .site_debris import detailprob


def channels(im, core):
    gray = im.astype("f")
    detail = abs(gray - cv.GaussianBlur(gray, (9, 9), 2))
    return np.stack([gray / 128 - 0.5, np.log1p(detail) / 2, core.astype("f")], 0)


def examples(raw, pairs, peaks, seed):
    rng = np.random.default_rng(seed)
    data = []
    for i, parts in pairs.items():
        im = raw[i]
        shapes = []
        for x, y, w, h, a in parts:
            shapes.append((x, y, cv.boxPoints(((0, 0), (2 * w, 2 * h), a))))
        for x, y, _ in peaks[i]:
            shapes.append((x, y, None))
        for x, y, box in shapes:
            patch = cv.getRectSubPix(im, (128, 128), (2 * x, 2 * y))
            label = np.zeros_like(patch)
            if box is None:
                cv.circle(label, (64, 64), 22, 1, -1)
            else:
                cv.fillConvexPoly(label, np.int32(box + 64), 1)
            r = int(rng.integers(1, 10))
            core = cv.erode(
                label,
                cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)),
            )
            noise = cv.resize(rng.standard_normal((6, 6)), (128, 128))
            core[noise < 0] = 0
            if core.any():
                patch = cv.resize(patch, (64, 64), interpolation=cv.INTER_AREA)
                data.append(
                    np.concatenate(
                        [channels(patch, core[::2, ::2]), label[None, ::2, ::2]]
                    )
                )
    return np.stack(data)


@torch.random.fork_rng(devices=[])
def fit(data, seed):
    torch.manual_seed(seed)
    x = torch.tensor(data)
    layers = []
    for i, d in enumerate([1, 1, 2, 4, 2, 1]):
        layers.extend(
            [nn.Conv2d(3 if i == 0 else 12, 12, 3, padding=d, dilation=d), nn.SiLU()]
        )
    net = nn.Sequential(*layers, nn.Conv2d(12, 1, 1)).to(
        memory_format=torch.channels_last
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(300):
        batch = x[torch.randint(len(x), (8,))]
        batch[:, 0] *= torch.rand(8, 1, 1) * 0.8 + 0.25
        batch[:, 1] *= torch.rand(8, 1, 1) * 0.6 + 0.55
        pred = net(batch[:, :3])[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(pred, batch[:, 3])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def expand(net, im, core):
    small = cv.resize(im, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
    x = channels(small, core[::2, ::2])
    prob = net(torch.tensor(x[None]))[0, 0].sigmoid().numpy()
    return cv.resize(prob, im.shape[::-1])


def proposals(im, core, p, peaks, parts, lengths):
    known = occupied(im, parts, lengths, r=13)
    for x, y, _ in peaks:
        cv.circle(known, (round(2 * x), round(2 * y)), 23, 1, -1)

    def grow(l):
        _, labels = cv.connectedComponents(np.uint8(core | ((p > l) & (known == 0))))
        return labels == labels[core][0]

    return [envelope(core), grow(0.5), grow(0.3)]


def has_hole(core):
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(~core))
    border = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    return any(
        i not in border and area > 0.05 * core.sum()
        for i, area in enumerate(stats[:, 4])
        if i
    )


def collect(root, archive):
    geometry = fit_geometry(root, radius_scale=2)
    if geometry is None:
        return None
    seeds = (42, 7)
    _, _, pairs, _, _, _, _, train, raw = geometry
    level, lengths, _, margin, read, locate, ts, nets = train_inventory(geometry, seeds)
    points = {i: locate(train[i]) for i in pairs}
    results = {}
    for seed, net in nets.items():
        data = examples(raw, pairs, points, seed)
        model = fit(data, seed)
        records = {}
        prior = archive[str(seed)][root.name]["images"]
        for key, row in prior.items():
            group, name = key.split("/")
            path = root / "test" / group / (name + ".png")
            im = read(path)
            peaks = locate(gray(path), extra=1)[:-1]
            parts = match(im, ts, level, peaks, margin, lengths)
            core = residual(
                im, peaks, parts, detailprob(net, color(im)), lengths, margin
            )
            p = expand(model, im, core)
            masks = proposals(im, core, p, peaks, parts, lengths)
            truth = (
                np.zeros_like(core)
                if group == "good"
                else load_mask(root, group, path, im.shape)
            )
            if list(count(core, truth)[1:]) != row[3][0]:
                raise ValueError(f"Residual changed for {key}")
            records[key] = [
                float(np.median(im[core])),
                has_hole(core),
                [count(m, truth)[1:] for m in masks],
            ]
        results[seed] = {"examples": len(data), "images": records}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    archive = json.loads(Path("normal_parts_mobile_support_results.json").read_text())
    print(
        json.dumps({p.name: collect(p, archive) for p in args.roots}, allow_nan=False)
    )
