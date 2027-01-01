"""Recover withheld tiles from other healthy views using learned relationships."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_atlas_report import batch, ranking, testset
from .shared_pigment_report import recount


def tiles(x):
    # Exclude the atlas contrast channels, which mix neighboring cells.
    return x[:, :, :6].reshape(-1, 4, 8, 4, 8, 6).transpose(2, 3).reshape(-1, 16, 384)


def grid(x):
    return x.reshape(-1, 4, 4, 8, 8).transpose(2, 3).reshape(-1, 1024)


def distances(q, bank):
    return (
        torch.cdist(q.transpose(0, 1), bank.transpose(0, 1)).square() / bank.shape[-1]
    )


def relations(bank):
    d = distances(bank, bank)
    i, j = torch.triu_indices(len(bank), len(bank), 1)
    values = d[:, i, j]
    scale = values.mean(1).clamp_min(0.0001)
    v = nn.functional.normalize(values - values.mean(1, keepdim=True))
    return scale, torch.stack(
        [
            v @ v.T,
            scale.log()[:, None].expand(-1, 16),
            scale.log()[None].expand(16, -1),
        ],
        2,
    )


def attend(d, rel, net):
    # Each row has an exact zero on its diagonal, independent of the query.
    weights = (
        torch.ones_like(rel[:, :, 0])
        if net is None
        else nn.functional.softplus(net(rel).squeeze(-1))
    )
    w = (
        weights.fill_diagonal_(0)
        if net is None
        else weights.masked_fill(torch.eye(len(weights), dtype=torch.bool), 0)
    )
    return (-(w @ d.flatten(1)).reshape_as(d)).softmax(-1)


@torch.random.fork_rng(devices=[])
def learn(banks, seed, steps=400):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    cache = []
    for bank in banks:
        scale, rel = relations(bank)
        d = distances(bank, bank) / scale[:, None, None]
        cache.append((bank, d, rel, scale))
    for k in range(steps):
        bank, d, rel, scale = cache[k % len(cache)]
        idx = torch.randperm(len(bank))
        a, b = idx[:16], idx[16:]
        pred = attend(d[:, a][:, :, b], rel, net) @ bank[b].transpose(0, 1)
        loss = ((pred - bank[a].transpose(0, 1)).square().mean((1, 2)) / scale).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def predict(q, bank, net):
    scale, rel = relations(bank)
    d = distances(q, bank) / scale[:, None, None]
    yield "position", bank.mean(0).expand_as(q)
    for name, model in [("uniform", None), ("learned", net)]:
        yield name, (attend(d, rel, model) @ bank.transpose(0, 1)).transpose(0, 1)


def measure(err, n, y, g, area, honest=False):
    # Use healthy validation residuals to estimate local variability and alarm limits.
    val = err[:n]
    z = grid((err / (val.mean(0) + 0.001)).reshape(len(err), 16, 64, 6).mean(3))
    if honest:
        # Keep each calibration photograph out of its own variance estimate.
        other = (val.sum(0) - val) / (n - 1)
        z[:n] = grid((val / (other + 0.001)).reshape(n, 16, 64, 6).mean(3))
    low = torch.quantile(z[:n], 0.99)
    mass = (z - low).relu().sum(1)
    pred = ((z[n:] > low) & (mass[n:, None] > mass[:n].max())).numpy()
    rows = list(zip(g, y.sum(1), (pred * y).sum(1), pred @ area, strict=True))
    auc = []
    for label in ("logical_anomalies", "structural_anomalies"):
        idx = g == label
        auc.append(
            100
            * np.mean(
                [
                    ranking(a, b, area)
                    for a, b in zip(z[n:].numpy()[idx], y[idx], strict=True)
                    if 0 < b.sum() < area.sum()
                ]
            )
        )
    return f"{val.mean():.6f} {recount(rows)} {auc[0]:.3f} {auc[1]:.3f}"


def run(roots, seeds):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    banks = [tiles(batch(sorted((r / "train/good").glob("*.png"))[:96])) for r in roots]
    nets = [learn(banks, s) for s in seeds]
    for root, bank in zip(roots, banks, strict=True):
        val = batch(sorted((root / "validation/good").glob("*.png")))
        x, y, g, area = testset(root)
        q = tiles(torch.cat([val, x]))
        for seed, net in zip(seeds, nets, strict=True):
            for name, p in predict(q, bank, net):
                for honest in [False, True]:
                    tag = "held" if honest else "self"
                    yield f"{seed} {root.name} {name} {tag} " + measure(
                        (p - q).square(), len(val), y, g, area, honest
                    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, *paths = sys.argv[1:]
    result = []
    for line in run(list(map(Path, paths)), [42, 7]):
        print(line, flush=True)
        result.append(line)
    file = Path("shared_context_tiles_held.txt")
    text = "\n".join(result) + "\n"
    if mode == "write":
        file.write_text(text)
    elif mode != "verify" or text != file.read_text():
        raise ValueError("Report mismatch")
