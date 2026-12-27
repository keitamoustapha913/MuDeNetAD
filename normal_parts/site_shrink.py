"""Learn to distinguish inward contraction from other changes in material coverage."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .materials import compartments, saturation


def coverage(im, level):
    m = np.uint8(saturation(im) > level)
    return cv.morphologyEx(m, cv.MORPH_CLOSE, np.ones((13, 13), "B"))


def compact(occ, part):
    x, y, w, h = cv.boundingRect(np.uint8(part))
    return cv.resize(
        np.float32(occ[y : y + h, x : x + w] * part[y : y + h, x : x + w]),
        (48, 48),
        interpolation=cv.INTER_AREA,
    )


def bank48(ims, level, parts):
    return np.stack(
        [
            [compact(mask, p) for p in parts]
            for im in ims
            for mask in [coverage(im, level)]
        ]
    )


def simulate(x):
    n = len(x)

    def rand():
        return torch.rand(n, 1, 1)

    action = torch.arange(n)[:, None, None] % 4
    theta = torch.eye(2, 3).repeat(n, 1, 1)
    theta[:, :, :2] *= 1 + rand() * 0.22 + 0.04
    theta[:, :, 2] = (torch.rand(n, 2) - 0.5) * 0.05
    grid = nn.functional.affine_grid(theta, (n, 1, 48, 48), align_corners=False)
    smaller = nn.functional.grid_sample(x[:, None], grid, align_corners=False)[:, 0]
    y, u = torch.meshgrid(
        torch.linspace(-1, 1, 48), torch.linspace(-1, 1, 48), indexing="ij"
    )
    angle = rand() * 6.283
    partial = x * ((y * angle.sin() + u * angle.cos()) < rand() * 1.7 - 0.85)
    hole = x * (
        ((y - 2 * rand() + 1) ** 2 + (u - 2 * rand() + 1) ** 2) > (rand() + 0.1) ** 2
    )
    return torch.where(
        action == 0,
        smaller,
        torch.where(action == 1, partial, torch.where(action == 2, hole, x)),
    ), (action[:, 0, 0] == 0).float()


def shrink_fit(bank, validation, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(bank)
    ref = x.mean(0)

    def describe(occ, mean):
        return nn.functional.avg_pool2d((mean - occ)[:, None], 4).flatten(1)

    net = nn.Sequential(nn.Linear(144, 32), nn.SiLU(), nn.Linear(32, 1), nn.Flatten(0))
    opt = torch.optim.AdamW(net.parameters(), lr=0.007)
    for _ in range(250):
        indices = torch.randint(len(x), (64,))
        region = torch.randint(x.shape[1], (64,))
        occ, target = simulate(x[indices, region])
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(describe(occ, ref[region])), target
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        cal = torch.from_numpy(validation)
        controls = []
        for _ in range(12):
            region = torch.randint(cal.shape[1], (128,))
            occ, target = simulate(cal[torch.randint(len(cal), (128,)), region])
            v = net(describe(occ, ref[region]))
            controls.append(
                [
                    v[(target == 0) & (region == i)].max().item()
                    if ((target == 0) & (region == i)).any()
                    else -np.inf
                    for i in range(len(ref))
                ]
            )
        cutoffs = np.max(controls, axis=0)

    def response(occ):
        with torch.no_grad():
            z = torch.from_numpy(occ)
            return (
                net(describe(z.flatten(0, 1), ref.repeat(len(z), 1, 1)))
                .numpy()
                .reshape(z.shape[:2])
            )

    return response, cutoffs


def quadrants(z):
    return z.reshape(len(z), z.shape[1], 2, 24, 2, 24).mean((3, 5))


def decisions(bank, val, seed):
    with torch.random.fork_rng(devices=[]):
        response, threshold = shrink_fit(bank, val, seed)
    ref = np.concatenate([bank, val])
    low = ref.mean((2, 3)).min(0)
    quarter = quadrants(ref).min(0)
    normal = np.maximum(0, response(ref).max(0))

    def choose(x):
        score = response(x)
        return {
            "area": x.mean((2, 3)) < low,
            "quarters": (quadrants(x) < quarter).all((2, 3)),
            "healthy": score > normal,
            "contrast": score > np.maximum(normal, threshold),
        }

    return choose


def learn(train, val, seed):
    level, parts = compartments(train)
    if len(parts) < 2:
        return None
    choose = decisions(bank48(train, level, parts), bank48(val, level, parts), seed)
    levels = [
        cv.threshold(
            np.concatenate([saturation(im)[p][::20] for im in train[::7]]),
            0,
            1,
            cv.THRESH_OTSU,
        )[0]
        for p in parts
    ]

    def proposals(im):
        selected = choose(bank48([im], level, parts))
        masks = {}
        for mode, flags in selected.items():
            if not flags.any():
                continue
            mask = np.zeros(im.shape[:2], bool)
            for i in np.flatnonzero(flags[0]):
                mask |= parts[i] & (coverage(im, levels[i]) == 0)
            if mask.any():
                masks[mode] = mask
        return masks

    return proposals


def refine(proposals, im, previous):
    if proposals is None or not previous.any():
        return previous
    return proposals(im).get("contrast", previous)
