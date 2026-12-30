"""Learn patch identities and test whether normally separate materials have mixed."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


@torch.random.fork_rng(devices=[])
def classify(data, regions, seed, steps=500, *, include_train=False):
    train, val, test = data
    # Erode uncertain boundaries before generating pseudo-labels.
    cores = np.stack(
        [
            cv.erode(m.astype("B"), np.ones((7, 7), "B")) > 0
            for m in [*regions, ~regions.any(0)]
        ]
    )
    if not cores.any((1, 2)).all():
        return None
    x = torch.tensor(train[::3, cores.any(0)])
    y = torch.tensor(cores[:, cores.any(0)].argmax(0))
    mean = x.mean((0, 1))
    std = x.std((0, 1)).clamp_min(0.001)
    x = (x - mean) / std
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 48),
        nn.SiLU(),
        nn.Linear(48, 24),
        nn.SiLU(),
        nn.Linear(24, len(cores)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(steps):
        ids = torch.randint(x.shape[1], (1024,))
        p = net(x[torch.randint(len(x), (1024,)), ids])
        loss = nn.functional.cross_entropy(p, y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(batch):
        return np.concatenate(
            [
                net((torch.from_numpy(batch[i : i + 10]) - mean) / std)
                .softmax(-1)
                .numpy()
                for i in range(0, len(batch), 10)
            ]
        )

    if include_train:
        return predict(val), predict(test), predict(train)
    return predict(val), predict(test)


def spread(probs, cell, indices):
    local = np.stack([cv.blur(im[..., indices], (7, 7)) for im in probs])[:, cell]
    uncertainty = ((local > 0.2) & (local < 0.8)).mean((1, 2))
    smallest = probs[:, cell][:, :, indices].mean(1).min(1)
    return uncertainty, smallest


def review(
    data, cells, regions, alerts, seed, *, dominance=False, material_boundary=False
):
    predictions = (
        classify(data, regions, seed, include_train=True)
        if material_boundary
        else classify(data, regions, seed)
    )
    changes = {}
    if predictions is None:
        return changes
    for cell in cells:
        children = np.flatnonzero((regions & cell).any((1, 2)))
        if len(children) != 2:
            continue
        normal, _ = spread(predictions[0], cell, children)
        observed, share = spread(predictions[1], cell, children)
        mixed = alerts[:, children].any(1) & (observed > normal.max()) & (share > 0.2)
        held, test = predictions[:2]
        outside = (1 - held[:, cell][:, :, children].sum(2)).mean(1).max()
        for i in np.flatnonzero(alerts[:, children].any(1)):
            p = test[i]
            isolated = alerts[i].sum() == alerts[i, children].sum()
            both = alerts[i, children].all()
            if isolated and both:
                # Missing material can also create many ambiguous boundary patches.
                if dominance:
                    shares = p[cell][:, children].mean(0)
                    if shares.max() > 0.8:
                        # One normal material has displaced its neighbor.
                        changes[i] = regions[children[shares.argmin()]]
                        continue
                absent = 1 - p[..., children].sum(2)
                if absent[cell].mean() > outside and all(
                    p[regions[k], k].mean() > 0.5 for k in children
                ):
                    mark = (absent > 0.5) & cell
                    if mark.any():
                        changes[i] = mark
                        continue
            if mixed[i]:
                changes[i] = changes.get(i, False) | cell
                continue
            if not isolated or both:
                continue
            k, other = children if alerts[i, children[0]] else children[::-1]
            # One material has extended into a neighbor that is still present.
            if min(p[regions[k], k].mean(), p[regions[k], other].mean()) > 0.3:
                mark = (cv.blur(p[..., other], (5, 5)) > 0.45) & regions[k]
                if mark.any():
                    changes[i] = mark
        if material_boundary:
            from . import site_material_boundary

            site_material_boundary.refine(
                changes,
                np.concatenate([predictions[2], held]),
                test,
                cell,
                regions,
                children,
                alerts,
            )
    return changes
