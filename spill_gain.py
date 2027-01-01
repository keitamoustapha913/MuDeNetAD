"""Estimate the Dice change from replacing a warning with a voted outline."""

import numpy as np
import torch
from torch import nn

from spill_identity import proposal


def simulate(seed, count=24000, *, relative=False, coupled=False):
    """Nested local masks with occasional warnings covering multiple objects."""
    if coupled and not relative:
        raise ValueError("Coupled errors require component scale")
    rng = np.random.default_rng(seed)
    # Work in units of one object's area. Apply noise in log area.
    objects = rng.integers(2, 13, count)
    scene = rng.random(count) < 0.5
    # Local defects may cover a fraction of a component or exceed its size.
    local = np.exp(rng.normal(size=count)) if relative else 1
    truth = np.where(scene, objects, local)
    prior = truth * np.exp(rng.normal(size=count) * rng.uniform(0, 1.5, count))
    spread = rng.uniform(0, 1, (count, 1))
    candidates = np.exp(rng.normal(size=(count, 4)) * spread)
    if relative:
        # Fits can agree on the wrong object, independently of their dispersion.
        distractor = scene | (rng.random(count) < 0.5)
        anchor = np.where(distractor, np.exp(rng.normal(0, 0.12, count)), truth)
        if coupled:
            # Competing outlines are less stable around an unrelated object.
            # When they miss, the existing warning may already be accurate.
            prior[distractor] = truth[distractor] * np.exp(
                rng.normal(0, 0.2, distractor.sum())
            )
            candidates = candidates ** np.where(distractor, 1.5, 0.5)[:, None]
        candidates *= anchor[:, None]
    candidates.sort(axis=1)
    # A two-vote pixel belongs to the second largest nested mask.
    area = candidates[:, -2]
    agreement = candidates[:, 0] / candidates[:, -1]

    def dice(x):
        return 2 * np.minimum(x, truth) / (x + truth)

    features = np.stack([np.log(area / prior), agreement], axis=1)
    if relative:
        features = np.column_stack((features, np.log(area)))
    return torch.tensor(features, dtype=torch.float32), torch.tensor(
        dice(area) - dice(prior), dtype=torch.float32
    )


@torch.random.fork_rng(devices=[])
def fit(seed, steps=800, *, relative=False, coupled=False):
    torch.manual_seed(seed)
    x, y = simulate(seed, relative=relative, coupled=coupled)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 32),
        nn.SiLU(),
        nn.Linear(32, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(steps):
        ids = torch.randint(len(x), (256,))
        loss = (net(x[ids]).flatten() - y[ids]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def gain(net, prior, area, agreement, reference=None):
    if isinstance(net, (list, tuple)):
        if not net:
            raise ValueError("Empty ensemble")
        return float(
            np.median([gain(model, prior, area, agreement, reference) for model in net])
        )
    if min(prior, area) <= 0 or not 0 <= agreement <= 1:
        raise ValueError("Invalid outline comparison")
    values = [np.log(area / prior), agreement]
    if reference is not None:
        if not np.isfinite(reference) or reference <= 0:
            raise ValueError("Invalid reference area")
        values.append(np.log(area / reference))
    return net(torch.tensor(values, dtype=torch.float32)).item()


def review(net, prior, masks, reference=None):
    if len(masks) != 4:
        raise ValueError("Expected four proposals")
    if not prior.any():
        return prior
    item = proposal(masks)
    if item is None:
        return prior
    region, _, agreement = item
    if region.shape != prior.shape:
        raise ValueError("Different grids")
    return (
        region
        if gain(net, prior.sum(), region.sum(), agreement, reference) > 0
        else prior
    )
