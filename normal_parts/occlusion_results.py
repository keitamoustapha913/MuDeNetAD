"""Cross-product neural selection of smaller outlines."""

import json
import lzma
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .quiet_results import ARCHIVE, COUNTS, SEEDS, audit, before, replay, strength

OUTPUT = Path("normal_parts_occlusion.xz")


def train(pairs, seed):
    x = torch.from_numpy(pairs).flatten(0, 1)
    y = torch.arange(len(x)) % 3
    mu = x.mean(0)
    scale = x.std(0).clamp_min(0.01)
    x = (x - mu) / scale
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        network = nn.Sequential(
            nn.Linear(x.size(-1), 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 3),
        )
        optimizer = torch.optim.AdamW(network.parameters(), lr=0.004)
        for _ in range(18):
            for idx in torch.randperm(len(x)).split(128):
                loss = nn.functional.cross_entropy(network(x[idx]), y[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    @torch.no_grad()
    def score(data):
        logits = network((torch.as_tensor(data, dtype=x.dtype) - mu) / scale)
        return (logits[..., 2] - logits[..., :2].logsumexp(-1)).numpy()

    return score


def neighbors(samples, data, count=5):
    from scipy.spatial import cKDTree

    scale = samples.reshape(-1, samples.shape[-1]).std(0).clip(0.01)
    positive = cKDTree(samples[:, 2] / scale)
    negative = cKDTree(samples[:, :2].reshape(-1, len(scale)) / scale)

    def distance(x):
        radius = positive.query(x / scale, count)[0].mean(-1)
        other = negative.query(x / scale, count)[0].mean(-1)
        return other / np.maximum(radius, 1e-8) - 1, radius

    margins, radii = distance(data["cal"])
    score, radius = distance(data["vectors"])
    return [
        float(max(0, margins[:, :2].max())),
        float(radii[:, 2].max()),
        dict(
            zip(
                data["keys"].tolist(),
                np.stack([score, radius], -1).tolist(),
                strict=True,
            )
        ),
    ]


def supported(record):
    floor, limit, values = record
    return {
        k for k, (ratio, radius) in values.items() if ratio > floor and radius <= limit
    }


def paired(rows, archive, scores, seed):
    proposed = replay(rows, archive[seed], True)
    result = {n: d.copy() for n, d in rows.items()}
    for n in rows:
        accepted = []
        for s in SEEDS:
            validation, images = archive[s][n]
            cutoff = max(strength(v, True) for v in validation)
            record = scores[s][n][2]
            if record[2].keys() != {
                k for k, v in images.items() if strength(v[:4], True) > cutoff
            }:
                raise ValueError("Missing nearest neighbor scores")
            accepted.append(supported(record))
        for k in set.intersection(*accepted):
            result[n][k] = proposed[n][k]
    return result


def current(seed):
    with lzma.open(ARCHIVE, "rt") as f:
        archive = json.load(f)
    with lzma.open(OUTPUT, "rt") as f:
        scores = json.load(f)
    return paired(before(seed), archive, scores, seed)


def evaluate(folder, seed):
    data = {}
    for n in COUNTS:
        with np.load(folder / f"{n}_{seed}.npz") as records:
            data[n] = dict(records)
    out = {}
    for exclude in [None, *COUNTS]:
        score = train(
            np.concatenate([v["train"] for n, v in data.items() if n != exclude]),
            int(seed),
        )
        for n, v in data.items():
            if exclude and n != exclude:
                continue
            cal = score(v["cal"])
            keys = v["keys"].tolist()
            out.setdefault(n, []).append(
                [
                    cal.tolist(),
                    dict(zip(keys, score(v["vectors"]).tolist(), strict=True)),
                ]
            )
    samples = np.concatenate([v["train"] for v in data.values()])
    for n, v in data.items():
        out[n].append(neighbors(samples, v))
    return out


def select(rows, archive, scores, mode, quantile):
    proposals = replay(rows, archive, True)
    result = {n: d.copy() for n, d in rows.items()}
    for n in rows:
        validation, images = archive[n]
        threshold = max(strength(v, True) for v in validation)
        cal, values = scores[n][mode]
        if values.keys() != {
            k for k, r in images.items() if strength(r[:4], True) > threshold
        }:
            raise ValueError("Incomplete scores")
        cutoff = max(0.0, np.quantile(np.array(cal)[:, :2], quantile))
        for k, score in values.items():
            if score > cutoff:
                result[n][k] = proposals[n][k]
    return result


def report(rows, archive, scores):
    for mode in (0, 1):
        for q in (0.0, 0.99, 1.0):
            out = select(rows, archive, scores, mode, q)
            changes = [
                (n, k)
                for n, d in rows.items()
                for k, v in d.items()
                if tuple(v) != tuple(out[n][k])
            ]
            metrics = [
                (round(v[0], 3), round(v[1], 3), v[2])
                for n, g, v in audit(out)
                if n == "all"
            ]
            print(mode, q, len(changes), metrics)
            if len(changes) < 9:
                print(changes)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with lzma.open(ARCHIVE, "rt") as f:
        archive = json.load(f)
    if len(sys.argv) > 1:
        scores = {s: evaluate(Path(sys.argv[1]), s) for s in SEEDS}
    else:
        with lzma.open(OUTPUT, "rt") as f:
            scores = json.load(f)
    for s in SEEDS:
        print(s)
        rows = before(s)
        report(rows, archive[s], scores[s])
        new = paired(rows, archive, scores, s)
        print(
            "paired",
            [
                (n, k)
                for n, d in rows.items()
                for k, v in d.items()
                if tuple(v) != tuple(new[n][k])
            ],
        )
        for n, g, v in audit(new):
            if n == "all" or new[n] != rows[n]:
                print(n, g, v)
    if len(sys.argv) > 1:
        with lzma.open(OUTPUT, "wt") as f:
            json.dump(scores, f, allow_nan=False)
