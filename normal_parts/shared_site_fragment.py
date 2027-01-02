"""Recover the orientation of a broken component from healthy cut examples."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .shared_mobile_sites import chroma
from .shared_site_completion import aligned, inputs, visible


def examples(images, cut, side):
    data = [item for im in images for item in aligned(im, cut, side)]
    body, gray, _ = zip(*data, strict=True)
    b = inputs(body).reshape(-1, side // 2, side // 2)
    g = inputs([a.astype("f") / 255 for a in gray]).reshape_as(b)
    v = inputs([visible(a).astype("f") for a in gray]).reshape_as(b)
    # Choose the end with more recurring signal beyond the colored silhouette.
    radius = b.mean(0).amax(0).gt(0.1).nonzero().min().item()
    center = side // 4
    signal = v[:, center - 2 : center + 2]
    flip = signal[:, :, :radius].sum((1, 2)) > signal[:, :, -radius:].sum((1, 2))
    values = torch.stack((b, b * g, v), 1)
    values[flip] = values[flip].flip((2, 3))
    return values


def simulate(bank, preserve=False):
    n, _, _, w = bank.shape
    # Always put the cut on the right before applying a random rotation.
    reverse = torch.rand(n) > 0.5
    x = bank.clone()
    x[reverse] = x[reverse].flip((2, 3))
    b = x[:, 0]
    fraction = torch.rand(n, 1) * 0.55 + 0.35
    weight = b.sum(1)
    keep = weight.cumsum(1) - weight / 2 <= fraction * weight.sum(1, keepdim=True)
    part = x * keep[:, None, None, :]
    if preserve:
        # Keep the surroundings on the cut side. Only erase the recurring
        # footprint of the object and the actual colored silhouette.
        common = (bank[:, 2].mean(0) > 0.4).float()
        support = common.expand(n, -1, -1).clone()
        support[reverse] = support[reverse].flip((1, 2))
        removed = F.max_pool2d(torch.maximum(support, b), 3, 1, 1) > 0.2
        part[:, 2] = torch.where(removed, part[:, 2], x[:, 2])
    coord = torch.arange(w) - (w - 1) / 2
    mass = part[:, 0].sum((1, 2)).clamp_min(1)
    center = torch.stack([(part[:, 0].sum(d) * coord).sum(1) / mass for d in (1, 2)], 1)
    angle = torch.rand(n) * 2 * torch.pi
    theta = x.new_zeros(n, 2, 3)
    theta[:, 0, 0] = theta[:, 1, 1] = angle.cos()
    theta[:, 0, 1] = angle.sin()
    theta[:, 1, 0] = -angle.sin()
    theta[:, :, 2] = center * 2 / w
    grid = F.affine_grid(theta, part.shape, align_corners=False)
    obs = F.grid_sample(part, grid, align_corners=False)
    return obs, theta[:, 0, :2], (~reverse).float()


def encode(obs):
    side = obs.shape[-1]
    if obs.size(1) == 3:
        return F.avg_pool2d(obs, 2).flatten(1)
    core = obs[:, :, side // 4 : side - side // 4, side // 4 : side - side // 4]
    return core.flatten(1)


@torch.random.fork_rng(devices=[])
def train(bank, seed, steps=550, preserve=False):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(encode(bank[:1]).size(1), 128),
        nn.SiLU(),
        nn.Linear(128, 64),
        nn.SiLU(),
        nn.Linear(64, 3),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for _ in range(steps):
        x, axis, end = simulate(bank[torch.randint(len(bank), (64,))], preserve)
        out = net(encode(x))
        loss = F.mse_loss(out[:, :2], axis) + 0.25 * F.binary_cross_entropy_with_logits(
            out[:, 2], end
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def fragment(im, cut, count, minimum, side):
    _, labels, stats, pts = cv.connectedComponentsWithStats(
        (chroma(im) > cut).astype("B")
    )
    sizes = stats[:, 4]
    ids = np.argsort(sizes[1:])[::-1] + 1
    if len(ids) < count:
        return None
    i = ids[count - 1]
    if not minimum / 3 <= sizes[i] < minimum:
        return None
    center = pts[i] * 2 + 0.5
    shape = (side, side)
    body = cv.resize((labels == i).astype("f"), im.shape[1::-1])
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f") / 255
    crop = np.stack(
        [
            cv.resize(
                cv.getRectSubPix(a, shape, tuple(center)),
                (side // 2, side // 2),
                interpolation=cv.INTER_AREA,
            )
            for a in (body, body * gray)
        ]
    )
    raw = cv.getRectSubPix(gray, shape, tuple(center))
    context = cv.resize(
        visible(raw * 255).astype("f"),
        (side // 2, side // 2),
        interpolation=cv.INTER_AREA,
    )
    return torch.from_numpy(np.concatenate([crop, context[None]])[None]), center


def template(bank, observed, tip):
    mean = bank.mean(0).numpy()
    if not tip:
        mean = mean[:, ::-1, ::-1]
    body, _, signal = mean
    weight = body.sum(0)
    keep = np.cumsum(weight) - weight / 2 <= observed.sum()
    part = body * keep
    y, x = np.indices(body.shape)
    center = np.array([(part * x).sum(), (part * y).sum()]) / part.sum()
    # Restrict the expected extension to recurring visible pixels.
    full = (body > 0.5) | (signal > 0.5)
    missing = full & ~keep[None, :]
    return part, missing, center


def rotate(src, center, angle, destination, shape):
    mat = cv.getRotationMatrix2D(tuple(center), -angle, 1)
    mat[:, 2] += destination - center
    return cv.warpAffine(src.astype("f"), mat, shape[::-1])


@torch.no_grad()
def proposals(net, context, intact, bank, item, shape):
    obs, pt = item
    seen = obs[0, 0].numpy()
    out = net(encode(obs[:, :2]))[0].numpy()
    angle = np.degrees(np.arctan2(out[1], out[0]))
    middle = np.array([(len(seen) - 1) / 2] * 2)
    options = []
    for tip in [False, True]:
        part, missing, center = template(bank, seen, tip)
        for a in range(0, 360, 5):
            match = rotate(part, center, a, middle, seen.shape)
            error = ((match - seen) ** 2).sum()
            options.append((error, a, tip, missing, center))

    def render(entry):
        _, a, _, mask, center = entry
        return (
            rotate(
                cv.resize(mask.astype("f"), None, fx=2, fy=2),
                center * 2 + 0.5,
                a,
                pt,
                shape,
            )
            > 0.5
        )

    closest = min(options, key=lambda row: row[0])

    def distance(row):
        return abs((row[1] - angle + 180) % 360 - 180)

    guided = min(
        (row for row in options if distance(row) <= 30), key=lambda row: row[0]
    )
    direct = min((row for row in options if row[2] == (out[2] > 0)), key=distance)
    outputs = {
        "nearest": render(closest),
        "network": render(direct),
        "guided": render(guided),
    }
    for key, model, view in (
        ("body_vote", net, obs[:, :2]),
        ("context", context, obs),
        ("intact", intact, obs),
    ):
        pred = vote(model, view)
        angle = np.degrees(np.arctan2(pred[1], pred[0]))
        choice = min((row for row in options if row[2] == (pred[2] > 0)), key=distance)
        outputs[key] = render(choice)
        refined = min(
            (row for row in options if distance(row) <= 15 and row[2] == choice[2]),
            key=lambda row: row[0],
        )
        outputs[key + "_fit"] = render(refined)
    return outputs


def vote(model, obs):
    # Reverse the view rotation before averaging the predicted vectors.
    angles = torch.arange(16) * 2 * torch.pi / 16
    matrices = torch.zeros(len(angles), 2, 3)
    matrices[:, 0, 0] = matrices[:, 1, 1] = angles.cos()
    matrices[:, 0, 1] = angles.sin()
    matrices[:, 1, 0] = -angles.sin()
    views = obs.expand(len(angles), -1, -1, -1)
    grid = F.affine_grid(matrices, views.shape, align_corners=False)
    y = model(encode(F.grid_sample(views, grid, align_corners=False)))
    axis = torch.bmm(matrices[:, :, :2], y[:, :2, None]).squeeze(2)
    return torch.cat([axis, y[:, 2:]], 1).mean(0).numpy()
