"""Learn recurring appearance groups inside regions agreed on by two networks."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_mix import learn


def intersect(a, b):
    result = []
    for u in a:
        for v in b:
            overlap = u & v
            if overlap.mean() >= 0.04 and overlap.sum() >= 0.6 * min(u.sum(), v.sum()):
                result.append(overlap)
    return result


def samples(data, mask):
    x = data[:, mask, :3]
    return np.concatenate([x, x / x.sum(-1, keepdims=True).clip(1) * 255], axis=-1)


def fit(x, seed, steps=300):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        x = torch.from_numpy(x)
        center = x.mean((0, 1))
        scale = x.std((0, 1)).clamp_min(1.0)
        z = (x - center) / scale
        net = nn.Sequential(nn.Linear(z.size(2), 24), nn.SiLU(), nn.Linear(24, 8))
        opt = torch.optim.AdamW(net.parameters(), lr=0.012)
        for _ in range(steps):
            i = torch.randint(len(z), (16, 1))
            j = torch.randint(z.size(1), (16, 96))
            batch = z[i, j]
            prob = net(batch).softmax(-1)
            p = prob.flatten(0, 1)
            centers = (p.T @ batch.flatten(0, 1)) / p.sum(0)[:, None].clamp_min(1e-6)
            error = ((batch[:, :, None] - centers) ** 2).mean(-1)
            # Favor distinct assignments with some support in every normal photo.
            usage = prob.mean(1)
            loss = (
                (prob * error).sum(-1).mean()
                - 0.08 * torch.log(usage + 0.001).mean()
                + 0.1 * (usage.mean(0) * 8 - 1).square().mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval(), center, scale


@torch.no_grad()
def measure(model, photos, mask):
    net, center, scale = model
    x = torch.from_numpy(samples(photos, mask))
    p = net((x - center) / scale).softmax(-1).numpy()
    rows = []
    for v in p:
        field = np.zeros((*mask.shape, 8), "f")
        field[mask] = v
        smoothed = cv.blur(field, (5, 5))[mask]
        rows.append(
            np.stack(
                [
                    v.mean(0),
                    (smoothed**2).mean(0),
                    (smoothed**4).mean(0),
                    smoothed.max(0),
                ]
            )
        )
    return np.stack(rows)


def shortage(normal, query):
    low = normal.min(0)
    # A rare appearance without a measurable minimum cannot establish absence.
    return np.where(low > 1e-4, low / query.clip(1e-6), 0).max(2)


def propose(train, query, n, masks, seed):
    if n < 2 or n >= len(query):
        raise ValueError("Missing validation or test photos")
    if not masks:
        return np.zeros((len(query), 4)), np.zeros(
            (len(query) - n, 4, *train.shape[1:3]), "f"
        )
    values = []
    for mask in masks:
        model = fit(samples(train, mask), seed)
        normal = measure(model, train, mask)
        obs = measure(model, query, mask)
        values.append(shortage(np.concatenate([normal, obs[:n]]), obs))
    scores = np.stack(values, 2)
    return scores.max(2), np.stack(masks).astype("f")[scores[n:].argmax(2)]


def regions(train):
    return intersect(learn(train, 42), learn(train, 7))


def inspect(prior, train, validation, images, seed):
    """Add missing-pattern or joint-composition warnings to blank spatial outputs."""
    from .site_mix import describe
    from .site_mix import propose as composition
    from .site_route import discover_route

    train = list(train)
    validation = list(validation)
    if discover_route(train, validation)[0] != "spatial":
        yield from prior
        return
    train = np.stack([describe(im) for im in train])
    query = np.stack([describe(im) for im in validation + list(images)])
    n = len(validation)
    parts = {s: learn(train, s) for s in (42, 7)}
    masks = intersect(parts[42], parts[7])
    confirms = []
    deficits = []
    changes = []
    for s in (42, 7):
        raw, _, _ = composition(train, query, n, s, masks=parts[s])
        confirms.append(raw[n:, 0] > 1)
        missing, regions_out = propose(train, query, n, masks, s)
        deficits.append(missing[n:, 1] > 4)
        scores, regions_joint, _ = composition(train, query, n, s, masks=masks)
        changes.append(scores[n:, 0] > 1.5)
        if s == seed:
            lost = regions_out[:, 1]
            joint = regions_joint[:, 0]
    if seed not in (42, 7):
        raise ValueError("Expected 42 or 7")
    absence = np.logical_and(*deficits) & np.logical_or(*confirms)
    change = np.logical_and(*changes)
    for i, (mask, a, b) in enumerate(zip(prior, absence, change, strict=True)):
        if mask.any() or not (a or b):
            yield mask
        else:
            field = lost[i] if a else joint[i]
            yield cv.resize(field, mask.shape[::-1]) > 0.5
