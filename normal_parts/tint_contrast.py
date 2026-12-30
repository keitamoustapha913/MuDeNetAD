"""Learn plausible color changes by contrasting normal pixels with synthetic tints."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .grid_material import bins
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


@torch.random.fork_rng(devices=[])
def palette(hist, seed):
    torch.manual_seed(seed)
    rgb = torch.tensor(np.indices((64, 64, 64)).reshape(3, -1).T, dtype=torch.float32)
    used = np.flatnonzero(hist)
    ids = torch.tensor(used)
    weights = torch.tensor(hist[used], dtype=torch.float32)

    def features(v):
        b, g, r = v.unbind(-1)
        return torch.stack([(v.mean(-1) - 32) / 16, (b - g) / 4, (r - g) / 4], -1)

    nn = torch.nn
    net = nn.Sequential(
        nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.008)
    samples = ids[torch.multinomial(weights, 600 * 1024, replacement=True)].reshape(
        600, -1
    )
    for indices in samples:
        normal = rgb[indices]
        noise = torch.randn_like(normal)
        changed = (
            (
                normal
                + (noise - noise.mean(1, keepdim=True))
                * (1 + torch.rand(len(normal), 1) * 9)
            )
            .round()
            .clamp(0, 63)
        )
        logits = net(features(torch.cat([normal, changed]))).flatten()
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, (torch.arange(len(logits)) >= len(normal)).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return net(features(rgb)).flatten().numpy()


def component(z, cut, seed=None):
    n, labels = cv.connectedComponents(np.uint8(z > cut))
    mass = np.bincount(labels.ravel(), weights=z.ravel(), minlength=n)
    mass[0] = 0
    if seed is not None:
        support = np.bincount(labels[seed], minlength=n)
        mass[support == 0] = 0
    i = mass.argmax()
    return float(mass[i]), (labels == i) & (i != 0)


def options(rare, score):
    base, mask = component(rare, 0.15)
    direct, raw = component(score, 0.24)
    # Grow only from the strongest coherent region of unusual training colors.
    blend = np.maximum(score, rare)
    _, grown = component(blend, 0.24, mask)
    return (base, mask), (direct, raw), (base, mask | grown)


def collect(root, seeds):
    hist = np.zeros(64**3, np.int64)
    for p in sorted(root.glob("train/good/*.png")):
        hist += np.bincount(bins(read(p)).ravel(), minlength=len(hist))
    rare = np.maximum(0, 5 - np.log1p(hist)).astype("f") / 5
    scores = {s: np.clip(palette(hist, s), 0, 6) / 6 for s in seeds}
    records = {s: {"limits": [0.0, 0.0, 0.0], "images": {}} for s in seeds}
    for g in ("val", *GROUPS):
        folder = root / ("validation/good" if g == "val" else "test/" + g)
        for p in sorted(folder.glob("*.png")):
            idx = bins(read(p))
            field = cv.blur(rare[idx], (11, 11))
            for s, table in scores.items():
                record = records[s]
                opts = options(field, cv.blur(table[idx], (9, 9)))
                values = [a for a, m in opts]
                if g == "val":
                    record["limits"] = np.maximum(record["limits"], values).tolist()
                elif any(a > b for a, b in zip(values, record["limits"], strict=True)):
                    truth = (
                        np.zeros_like(idx, bool)
                        if g == "good"
                        else load_mask(root, g, p, idx.shape)
                    )
                    record["images"][g + "/" + p.stem] = [
                        values,
                        int(truth.sum()),
                        [count(m, truth)[1:] for _, m in opts],
                    ]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    rows = {42: {}, 7: {}}
    for root in args.roots:
        for seed, record in collect(root, rows).items():
            rows[seed][root.name] = record
    print(json.dumps(rows, allow_nan=False))
