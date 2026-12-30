"""Learn angular gaps and radial shifts from simulated damage to intact rims."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import site_pair_accounting as accounting
from . import site_sector_completion as sectors
from .data import load_normals, read

POLICIES = ("interrupted_span", "local_bend", "bilateral_bend")


@torch.random.fork_rng(devices=[])
def fit(bank, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(bank).reshape(-1, 28, 128) / 128 - 1
    net = nn.Sequential(
        nn.Conv1d(28, 48, 5, padding=2, padding_mode="circular"),
        nn.SiLU(),
        nn.Conv1d(48, 32, 5, padding=6, dilation=3, padding_mode="circular"),
        nn.SiLU(),
        nn.Conv1d(32, 32, 5, padding=14, dilation=7, padding_mode="circular"),
        nn.SiLU(),
        nn.Conv1d(32, 3, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(650):
        n = 48
        z = x[torch.randint(len(x), (n,))]
        # Move the sides of each gap independently, tapering back to the normal radius.
        theta = (torch.arange(128) - torch.randint(128, (n, 1)) + 64) % 128 - 64
        width = torch.randint(5, 35, (n, 1))
        gap = ((width - theta.abs()) * 0.9).sigmoid() * (torch.rand(n, 1) > 0.25)
        delta = (theta.abs() - width).clip(0)
        sides = (torch.rand(n, 2) > 0.45) * torch.randint(-9, 10, (n, 2))
        shift = (
            torch.where(theta > 0, sides[:, 0:1], sides[:, 1:2])
            * (1 - delta / torch.randint(14, 50, (n, 1))).clip(0)
            * (gap.max(1, keepdim=True).values > 0.5)
        )
        radius = torch.arange(28)[None, :, None] - shift[:, None]
        grid = torch.stack(
            [(torch.arange(128) / 63.5 - 1).expand_as(radius), radius / 13.5 - 1], -1
        )
        shifted = F.grid_sample(
            z[:, None], grid, align_corners=True, padding_mode="border"
        )[:, 0]
        fill = z[:, :5].mean(1, keepdim=True) + 0.08 * torch.randn(n, 1, 1)
        edit = (
            shifted * (1 - gap[:, None])
            + fill * gap[:, None]
            + torch.randn_like(z) * 0.015
        )
        logits = net(edit)
        target = torch.stack(
            [gap, (shift > 2).float() * (1 - gap), (shift < -2).float() * (1 - gap)], 1
        )
        loss = F.binary_cross_entropy_with_logits(logits, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def score(net, views):
    return (
        torch.cat(
            [
                net(z).sigmoid()
                for z in (torch.from_numpy(views).reshape(-1, 28, 128) / 128 - 1).split(
                    128
                )
            ]
        )
        .numpy()
        .reshape(*views.shape[:2], 3, 128)
    )


def calibrate(net, groups, cutoff):
    mass = []
    for bank, rows in groups:
        valid = rows[:, : bank.shape[1], 0] > cutoff
        shifts = score(net, bank).sum(-1)[:, :, 1:].max(-1)
        mass.extend(shifts[valid])
    return np.percentile(mass, 99.95) if mass else np.inf


def outline(shape, point, pred, bounds, radius):
    gap, outward, inward = pred > 0.3
    lo, hi = bounds
    width = hi - lo

    def grow(x):
        span = len(x) // 10
        return np.logical_or.reduce([np.roll(x, k) for k in range(-span, span + 1)])

    def sector(active, a=lo, b=hi):
        return sectors.sector(shape, point, active, (a, b), radius)

    if gap.any() and outward.any():
        spread = grow(outward)
        extra = sector(spread, hi, hi + width // 2)
        local = sector(gap | spread) | extra
        # The angular seam can cut through a gap. Test both sides on the circle.
        side = len(gap) // 20
        if all((np.roll(gap, k) & ~gap & outward).any() for k in (-side, side)):
            whole = sector(np.ones_like(gap), lo - 1, hi) | extra
            return local, whole
        return local, local
    if gap.any():
        return None, None
    if inward.any():
        moved = sector(grow(inward), max(0, lo - width // 2), hi)
        return moved, moved
    if outward.any():
        moved = sector(outward)
        return moved, moved
    return None, None


def predict(im, row, reviewer, net, limit):
    prior, _, _, cut, _, bounds, _ = reviewer.rim
    points = row[: reviewer.count]
    x = accounting.profiles(im, points[:, 1:], reviewer.reach)[None]
    pred = score(net, x)[0]
    mass = pred[:, 1:].sum(-1).max(-1)
    eligible = (points[:, 0] > cut) & (mass > limit)
    if not eligible.any():
        return None, None
    eligible &= sectors.score(prior, x)[0].max(-1) > 0.25
    if not eligible.any():
        return None, None
    j = np.where(eligible, mass, -np.inf).argmax()
    return outline(im.shape[:2], points[j, 1:], pred[j], bounds, reviewer.reach)


def inspect(root, paths, areas, reviewer, evidence, seed):
    if reviewer.rim is None:
        return
    pattern, rows, _ = evidence

    def collect(folder):
        images = load_normals(root / folder / "good")
        locations = accounting.compact.examples(
            [accounting.reduced(im) for im in images], pattern[0], reviewer.count
        )[0]
        bank = np.stack(
            [
                accounting.profiles(im, r[: reviewer.count, 1:], reviewer.reach)
                for im, r in zip(images, locations, strict=True)
            ]
        )
        return bank, locations

    train = collect("train")
    net = fit(train[0], seed)
    limit = calibrate(net, [train, collect("validation")], reviewer.rim[3])
    for path, row, area in zip(paths, rows, areas, strict=True):
        if area > np.pi * reviewer.reach**2:
            yield None, None
        else:
            yield predict(read(path), row, reviewer, net, limit)
