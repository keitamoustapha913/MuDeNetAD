"""Recognize all occupants of an overfilled position from normal landmarks."""

import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn import functional as F


def learn(points, centers, radius, seed, steps=300):
    """Estimate a point's role independently so repeated roles are possible."""
    k = len(centers)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor((points - centers.mean(0)) / radius, dtype=torch.float32)
        net = nn.Sequential(
            nn.Linear(2, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, k)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(steps):
            batch = x[torch.randint(len(x), (32,))]
            logits = net(batch).flatten(0, 1)
            loss = F.cross_entropy(logits, torch.arange(k).repeat(len(batch)))
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def classify(p):
        return (
            net(torch.tensor((p - centers.mean(0)) / radius, dtype=torch.float32))
            .argmax(-1)
            .numpy()
        )

    return classify


def duplicates(points, extra, labels):
    """Only expand the alarm around roles implicated by the one-to-one matcher."""
    if not len(extra):
        return np.empty((0, 2))
    ids = cdist(extra, points).argmin(1)
    return points[np.isin(labels, labels[ids])]


def candidates(inv, image):
    # Recover lower peaks only when the old list runs out of space.
    model = inv.model
    points, scores = model.locate(image)
    if scores[-1] >= inv.threshold:
        points, scores = model.candidates(image, 2 * model.count + 1)
    return points[scores >= inv.threshold]
