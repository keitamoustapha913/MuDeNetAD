"""Find spatially coherent appearances that recur together in normal images."""

import numpy as np
import torch
from torch import nn


def features(data, mask):
    x = data[:, mask]
    rgb = x[..., :3]
    return np.concatenate([x, rgb / rgb.sum(-1, keepdims=True).clip(1) * 255], axis=-1)


def fit(train, mask, seed, steps=250):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.from_numpy(features(train, mask))
        center = x.mean((0, 1))
        scale = x.std((0, 1)).clamp_min(0.1)
        z = (x - center) / scale
        coords = torch.tensor(np.column_stack(np.where(mask)), dtype=torch.float32)
        near = torch.cdist(coords, coords).topk(5, largest=False).indices[:, 1:]
        net = nn.Sequential(
            nn.Linear(z.size(2), 32), nn.SiLU(), nn.Linear(32, 8), nn.Tanh()
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.008)
        for _ in range(steps):
            i = torch.randint(len(z), (16, 1))
            j = torch.randint(z.size(1), (16, 128))
            k = near[j, torch.randint(4, j.shape)]
            a, b = net(torch.cat([z[i, j], z[i, k]], 1)).chunk(2, dim=1)
            # Favor neighbors that agree, but discourage uniform responses in each image.
            loss = (a - b).square().mean() - 0.5 * torch.log(a.var(1) + 0.01).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), center, scale


@torch.no_grad()
def measure(model, query, mask, n, raw=False):
    net, center, scale = model
    x = (torch.from_numpy(features(query, mask)) - center) / scale
    a = x.clamp(-2, 2) / 2 if raw else net(x)
    y, z = np.where(mask)
    field = torch.zeros(
        len(query), max(y) - min(y) + 1, max(z) - min(z) + 1, a.size(-1)
    )
    field[:, y - y.min(), z - z.min()] = a
    selected = torch.tensor(mask[y.min() : y.max() + 1, z.min() : z.max() + 1])
    smooth = nn.functional.avg_pool2d(field.permute(0, 3, 1, 2), 5, stride=1, padding=2)
    smooth = smooth[:, :, selected].transpose(1, 2)
    amounts = torch.cat([smooth.relu(), (-smooth).relu()], 2)

    def shortage(v):
        return (v[:n].amin(0) / v.clamp_min(0.0001)).amax(1)

    return torch.stack(
        [
            shortage(a.var(1)),
            shortage(smooth.var(1)),
            shortage(amounts.square().mean(1)),
            shortage(amounts.amax(1)),
        ],
        1,
    )[n:].numpy()


def choose(scores, areas, occupied, cut=2):
    """Replace a local warning only when a single region loses diversity."""
    selected = np.flatnonzero(np.asarray(scores) > cut)
    if len(selected) == 1:
        j = int(selected[0])
        if occupied <= 2.5 * areas[j]:
            return j
    return None


def inspect(train, validation, photos, prior):
    import cv2 as cv

    from .discovery import appearance_modes
    from .site_density import regions
    from .site_hide import describe as thumbnail
    from .site_mix import describe
    from .site_route import discover_route

    train, validation, photos, prior = map(list, (train, validation, photos, prior))
    if len(photos) != len(prior):
        raise ValueError("Expected one mask per photo")
    if (
        not photos
        or discover_route(train, validation)[0] != "spatial"
        or len(np.unique(appearance_modes(np.stack([thumbnail(im) for im in train]))))
        != 1
    ):
        return prior
    x = np.stack([describe(im) for im in train])
    masks = regions(x)
    if not masks:
        return prior
    q = np.stack([describe(im) for im in validation + photos])
    scores = []
    for mask in masks:
        values = [
            measure(fit(x, mask, s), q, mask, len(validation))[:, 0] for s in (42, 7)
        ]
        scores.append(np.minimum(*values).astype(float).round(4))
    out = []
    for old, v in zip(prior, np.stack(scores, 1), strict=True):
        proposals = [
            cv.resize(mask.astype("f"), old.shape[::-1]) > 0.5 for mask in masks
        ]
        j = choose(v, [m.sum() for m in proposals], old.sum())
        out.append(old if j is None else proposals[j])
    return out
