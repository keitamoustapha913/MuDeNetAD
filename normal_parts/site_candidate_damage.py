"""Learn local damage from synthetic edits to high-ranked healthy detections."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import site_fragment_vote as fragments


def patches(images, rows, side):
    return np.stack(
        [
            [
                cv.resize(
                    cv.getRectSubPix(image, (side, side), (float(x), float(y))),
                    (24, 24),
                    interpolation=cv.INTER_AREA,
                )
                for _, x, y in row
            ]
            for image, row in zip(images, rows, strict=True)
        ]
    )


def tensor(x):
    return torch.from_numpy(x).flatten(0, 1).permute(0, 3, 1, 2).float() / 255


def footprint(positive):
    """Separate bright material from the local background in a typical crop."""
    template = positive.mean(1).median(0).values
    _, support = cv.threshold(
        (template.numpy() * 255).astype("B"), 0, 1, cv.THRESH_OTSU
    )
    return torch.from_numpy(support).float()[None, None]


def simulate(positive, negative, b, support=None):
    def pick(bank):
        return bank[torch.randint(len(bank), (b,))]

    x = pick(positive)
    bg = pick(negative)
    center = torch.rand(b, 2, 1, 1) * 18 - 9
    axis = torch.arange(24) - 11.5
    grid = torch.stack(torch.meshgrid(axis, axis, indexing="ij"))
    distance = (grid - center).square().sum(1, keepdim=True)
    radius = 3 + torch.rand(b, 1, 1, 1) * 11
    blob = (distance < radius.square()).float()
    bright = x.mean(1, keepdim=True) > 0.42
    shade = torch.rand(b, 1, 1, 1) * 0.28
    color = torch.rand(b, 3, 1, 1)
    mode = torch.arange(b)[:, None, None, None] % 3
    target = torch.where(mode == 2, blob, blob * bright)
    fill = torch.where(mode == 0, shade, torch.where(mode == 1, color, bg))
    if support is not None:
        # Learn erasure and recoloring on expected material, and additions
        # on its complement. Large edits may span an entire part.
        blob = torch.where(torch.rand(b, 1, 1, 1) < 0.2, torch.ones_like(blob), blob)
        dark = x.mean(1, keepdim=True) < 0.42
        addition = (
            grid.square().sum(0) < (3 + torch.rand(b, 1, 1, 1) * 4).square()
        ).float()
        target = torch.where(mode == 2, addition * dark, blob * support)
        material = torch.roll(x, shifts=8, dims=3)
        fill = torch.where(mode == 2, material.clamp_min(0.55), fill)
        alpha = F.avg_pool2d(target, 3, stride=1, padding=1)
        alpha = (target + alpha) * 0.5
    else:
        alpha = F.avg_pool2d(target, 3, stride=1, padding=1)
    changed = x * (1 - alpha) + fill * alpha
    masks = torch.cat([torch.zeros_like(target), torch.zeros_like(target), target])
    return torch.cat([pick(positive), bg, changed]), masks


class DamageNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv2d(3, 12, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(12, 24, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(24, 32, 3, 1, 1),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.SiLU(),
        )
        self.decode = nn.Sequential(nn.Conv2d(32, 16, 3, 1, 1), nn.PixelShuffle(4))
        self.judge = nn.Sequential(
            nn.Flatten(), nn.Linear(32 * 6 * 6, 32), nn.SiLU(), nn.Linear(32, 1)
        )

    def forward(self, x):
        h = self.encode(x)
        return self.judge(h).flatten(), self.decode(h)


@torch.random.fork_rng(devices=[])
def fit(crops, k, seed, steps=550, *, aligned=False):
    torch.manual_seed(seed)
    pos = tensor(crops[:, :k])
    neg = tensor(crops[:, k:])
    support = footprint(pos) if aligned else None
    net = DamageNet()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(steps):
        x, y = simulate(pos, neg, 32, support)
        score, mask = net(x)
        label = (y.sum((1, 2, 3)) > 4).float()
        loss = F.binary_cross_entropy_with_logits(
            score, label
        ) + F.binary_cross_entropy_with_logits(mask, y, pos_weight=torch.tensor(5.0))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def infer(net, crops):
    scores, masks = zip(*(net(x) for x in tensor(crops).split(128)))
    n, k = crops.shape[:2]
    return torch.cat(scores).reshape(n, k).numpy(), torch.cat(masks).sigmoid().reshape(
        n, k, 24, 24
    ).numpy()


def project(shape, point, side, scores):
    """Paste a soft patch back into the candidate's own image coordinates."""
    x, y = np.rint(point).astype(int) - side // 2
    h, w = shape
    mask = np.zeros(shape, bool)
    left, top = max(x, 0), max(y, 0)
    right, bottom = min(x + side, w), min(y + side, h)
    if left < right and top < bottom:
        patch = cv.resize(scores, (side, side))
        mask[top:bottom, left:right] = (
            patch[top - y : bottom - y, left - x : right - x] > 0.5
        )
    return mask


def review(prior, truth, rows, side, validation, test, k, *, blank=True):
    """Challenge broad inventory alarms or fill blank predictions."""
    v, _ = validation
    q, masks = test
    limit = max(0.0, float(v[:, :k].max()))
    result = []
    for row, target, points, score, patches in zip(
        prior, truth, rows, q, masks, strict=True
    ):
        good, logical, area, annotated, _ = row
        j = int(np.argmax(score[:k]))
        if score[j] > limit and ((blank and area == 0) or area > side**2 * len(points)):
            mask = project(target.shape, points[j, 1:], side, patches[j])
            if mask.any():
                row = good, logical, mask.sum(), annotated, (mask & target).sum()
        result.append(row)
    return result


def rotations(net, crops):
    scores, masks = [], []
    for turn in range(4):
        q, m = infer(net, np.rot90(crops, turn, (2, 3)).copy())
        scores.append(q)
        masks.append(np.rot90(m, -turn, (2, 3)))
    return np.mean(scores, 0), np.mean(masks, 0)


def rare_mask(model, image):
    from .site_color_density import concentration, indices, outline

    ids = indices(image)
    fields = []
    for level in ("density1", "density2", "density3"):
        field = concentration(model.tables[level][ids])
        if field.max() <= model.limits[level]:
            return None
        fields.append(field)
    return outline(fields[1], model.limits["density2"])


def color_review(model, images, truth, prior):
    result = []
    for im, target, row in zip(images, truth, prior, strict=True):
        mask = rare_mask(model, im)
        g, l, a, b, _ = row
        if mask is not None and (a == 0 or a > 10 * mask.sum()):
            row = (g, l, mask.sum(), b, (mask & target).sum())
        result.append(row)
    return result


EDGE_METHODS = ("gap_network", "gap_contrast", "gap_joint")


def fit_gaps(model, images, groups, prior, truth, seed):
    """Also check confident candidates for a break in a learned bright band."""
    from .site_arc_gap import ArcGap, measures, outline, polar

    side = len(model.pattern)
    k = model.population.count
    cutoff = model.population.cutoff
    result = {name: list(prior) for name in EDGE_METHODS}
    if side < 16:
        return result, None

    def samples(ims, group):
        return np.stack(
            [
                polar(im, row[:k, 1:], side)
                for im, row in zip(ims, group[0], strict=True)
            ]
        )

    train, validation, test = images
    arc = ArcGap.fit(
        samples(train, groups[0]),
        groups[1][0][:, :k],
        samples(validation, groups[1]),
        cutoff,
        seed,
    )
    if arc is None:
        return result, None
    logits, values = measures(arc.net, samples(test, groups[2]))
    for i, (entry, target, candidates) in enumerate(
        zip(prior, truth, groups[2][0], strict=True)
    ):
        good, logical, area, annotated, _ = entry
        if area and area <= side**2 * len(candidates):
            continue
        row = candidates[:k]
        for j, name in enumerate(EDGE_METHODS):
            scores = np.where(row[:, 0] > cutoff, values[i, :, j], -np.inf)
            part = scores.argmax()
            if scores[part] > arc.limits[j]:
                mask = outline(target.shape, row[part, 1:], logits[i, part], arc.radii)
                if mask.any():
                    result[name][i] = (
                        good,
                        logical,
                        mask.sum(),
                        annotated,
                        (mask & target).sum(),
                    )
    return result, arc


def gaps(model, images, groups, prior, truth, seed):
    return fit_gaps(model, images, groups, prior, truth, seed)[0]


METHODS = (
    "prior",
    "single",
    "all_candidates",
    "rotation",
    "color",
    "joint",
    "aligned",
    *EDGE_METHODS,
    *fragments.METHODS,
)


def evaluate(model, images, groups, prior, truth, seed, *, span=None):
    from .site_color_density import ColorDensity

    train, val, test = images
    side = len(model.pattern)
    k = model.population.count
    if k >= groups[0][0].shape[1]:
        return dict.fromkeys(METHODS, prior)
    x, v, t = [patches(ims, g[0], side) for ims, g in zip(images, groups, strict=True)]
    net = fit(x, k, seed)
    aligned = fit(x, k, seed, aligned=True)
    raw = [infer(net, a) for a in (v, t)]
    average = [rotations(net, a) for a in (v, t)]
    extra = [infer(aligned, a) for a in (v, t)]
    color = color_review(ColorDensity.learn(train, val, seed), test, truth, prior)
    rows = groups[2][0]
    joint = review(color, truth, rows, side, *average, k)
    localized = review(joint, truth, rows, side, *extra, k, blank=False)
    edges, arc = fit_gaps(model, images, groups, localized, truth, seed)
    return {
        "prior": prior,
        "single": review(prior, truth, rows, side, *raw, k),
        "all_candidates": review(prior, truth, rows, side, *average, rows.shape[1]),
        "rotation": review(prior, truth, rows, side, *average, k),
        "color": color,
        "joint": joint,
        "aligned": localized,
        **edges,
        **fragments.evaluate(
            model, images, groups, edges["gap_joint"], truth, arc, span, seed
        ),
    }


def extend(previous, results):
    return {
        seed: results[seed]
        if seed in results
        else dict.fromkeys(METHODS, rows["predictable"])
        for seed, rows in previous.items()
    }
