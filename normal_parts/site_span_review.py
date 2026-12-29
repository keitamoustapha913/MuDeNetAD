"""Confirm elongated part lengths and inspect unexplained foreground."""

import cv2 as cv
import numpy as np
import torch

from . import extent_dense as dense
from .site_template_completion import enclosure


def aligned(ims, pairs, scale):
    start, end = pairs.transpose(2, 0, 1, 3)
    unit = (end - start) / np.linalg.norm(end - start, axis=2, keepdims=True)
    centers = start + unit * scale * 0.65
    angles = np.rad2deg(np.arctan2(unit[:, :, 1], unit[:, :, 0]))
    return np.stack(
        [
            dense.sample(im, c, scale, a[:, None], compact=False)[0][:, 0]
            for im, c, a in zip(ims, centers, angles, strict=True)
        ]
    )


def search(im, points, scale, template):
    """Choose a direction for each anchor using the whole aligned object."""
    angles = np.broadcast_to(np.arange(0, 360, 3), (len(points), 120))
    patches, _ = dense.sample(im, points, scale, angles, compact=False)
    # Removing the column mean emphasizes contrast across the shaft.
    norm = patches.astype("f")
    norm -= norm.mean(2, keepdims=True)
    ref = template - template.mean(1, keepdims=True)
    score = np.einsum("ijkl,nkl->ijn", norm, ref) / np.sqrt(
        (norm**2).sum((2, 3))[:, :, None] * (ref**2).sum((1, 2)) + 1
    )
    return (
        score.max(1),
        score.argmax(1) * 3,
        patches[np.arange(len(points)), score.max(2).argmax(1)],
    )


def encode(images):
    x = torch.tensor(images.astype("f") / 128 - 1)
    return torch.stack([x[:, k : k + 5].mean(1) for k in range(2, 47, 5)], 1)


@torch.random.fork_rng(devices=[])
def fit(images, expected, seed, steps=300):
    """Predict occupied columns from normal strips and their inferred spans."""
    from torch import nn

    torch.manual_seed(seed)
    x = encode(images.reshape(-1, 49, 106))
    y = torch.tensor(
        np.arange(106)[None, :] < np.tile(expected, len(images))[:, None]
    ).float()
    net = nn.Sequential(
        nn.Conv1d(9, 24, 7, padding=3),
        nn.SiLU(),
        nn.Conv1d(24, 16, 5, padding=2),
        nn.SiLU(),
        nn.Conv1d(16, 1, 3, padding=1),
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    for _ in range(steps):
        idx = torch.randint(len(x), (32,))
        data = x[idx]
        if torch.rand(()) > 0.5:
            data = data.flip(1)
        data = torch.roll(data, int(torch.randint(-2, 3, ())), 1)
        score = net(data)[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(
            score[:, 15:], y[idx, 15:]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, images):
    p = net(encode(images.reshape(-1, 49, 106)))[:, 0].sigmoid()
    return p.numpy().reshape(-1, 2, 106)


def part_support(im, rec, pts, estimate, pred, scale, radius):
    expected = np.zeros(im.shape[:2], "B")
    for x, y in np.rint(
        (pts[:-1, :2] + 0.5) * im.shape[1::-1] / [256, 192] - 0.5
    ).astype(int):
        cv.circle(expected, (x, y), round(1.08 * radius), 1, -1)
    center = rec[2][:2, 24, 5]
    idx = estimate[0].argmax(1)
    angle = estimate[1][np.arange(2), idx]
    for c, a, length in zip(center, angle, pred, strict=True):
        d = np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))])
        head = tuple(np.rint(c).astype(int))
        tip = tuple(np.rint(c + (length - 5) * scale / 10 * d).astype(int))
        cv.circle(expected, head, radius, 1, -1)
        cv.line(expected, head, tip, 1, round(1.8 * scale))
    return expected


def residual(im, rec, pts, estimate, pred, region, scale, radius):
    expected = part_support(im, rec, pts, estimate, pred, scale, radius)
    return texture_residual(im, expected, region)


def texture_residual(im, expected, region):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    texture = cv.blur(abs(gray - cv.blur(gray, (5, 5))), (7, 7))
    raw = np.uint8((texture > 8) & (expected == 0) & region)
    mask = cv.morphologyEx(raw, cv.MORPH_CLOSE, np.ones((9, 9), "B"))
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    if len(stats) < 2:
        return 0, None
    k = stats[1:, 4].argmax() + 1
    return int(stats[k, 4]), labels == k


def train_review(
    selected,
    pairs,
    detector,
    val,
    validation,
    result,
    seed,
    *,
    blend_indices=None,
    profile_inventory=False,
):
    """Learn transverse occupancy from the same normal contours as the detector."""
    points, limit, radius, _, _ = result
    scale = detector[3]
    patterns = detector[4]
    # dense.sample places the center at column 5, 0.65 scale units from the start.
    spans = np.linalg.norm(pairs[:, :, 1] - pairs[:, :, 0], axis=2)
    lengths = np.median(spans, axis=0)
    expected = np.rint(lengths / scale * 10 - 1.5).astype(int)
    if len(expected) != 2 or expected[0] >= expected[1] or not len(val):
        return None
    samples = aligned(selected, pairs, scale)
    template = np.median(samples, 0).astype("f")
    network = fit(samples, expected, seed)
    width = max(1, round(radius * val.shape[2] / 256))
    support = enclosure(points[0], radius, val.shape[1:3])
    inner = cv.erode(support.astype("B"), np.ones((2 * width - 1,) * 2, "B")) > 0
    tolerance = np.ptp(expected) / 6

    def inspect(im, record, pts):
        estimate = search(im, record[2][:2, 24, 5], scale, template)
        probs = predict(network, estimate[2])[0]
        ends = np.cumsum(2 * probs - 1, 1).argmax(1) + 1
        if np.max(abs(np.sort(ends) - expected)) > tolerance:
            return None, estimate
        return residual(im, record, pts, estimate, ends, inner, scale, width), estimate

    blend_net = None
    if blend_indices is not None and 5 < expected[1] < samples.shape[-1]:
        from . import site_blended_parts as blend

        data = blend.synthesize(
            selected,
            pairs,
            points[0][list(blend_indices)],
            samples,
            patterns,
            inner,
            seed,
        )
        if data is not None:
            blend_net = blend.fit(data, seed)
            bright = np.percentile(samples, 75)

    def remaining(im, record, pts, estimate):
        # Exclude both proposed directions through the longest normal span.
        longest = expected[1]
        excluded = part_support(im, record, pts, estimate, [longest] * 2, scale, width)
        for grid in record[2][:2]:
            head, tip = np.rint(grid[24, [5, longest]]).astype(int)
            cv.line(excluded, head, tip, 1, round(1.7 * scale))
        return blend.candidate(blend_net, im, excluded, inner)

    weights = []
    areas = []
    for im, record, pts in zip(val, validation, points[1], strict=True):
        check, estimate = inspect(im, record, pts)
        if blend_net is not None:
            weights.append(remaining(im, record, pts, estimate)[0])
        if check is not None:
            areas.append(check[0])
    if len(areas) < len(val) / 2:
        return None
    # A sampled pixel covers two longitudinal units and one transverse unit.
    typical = min(p.sum() for p in patterns) * 2 * (scale / 20) ** 2
    threshold = max(3 * max(areas), typical / 4)
    third = max(rec[0][2] for rec in validation)

    def review(i, im, record, mask):
        pts = points[2][i]
        if pts[-1, 2] > limit or pts[-2, 2] <= limit:
            return mask
        check, estimate = inspect(im, record, pts)
        proposal = None
        if profile_inventory and blend_net is not None and mask.any():
            from . import site_profile_inventory

            proposal = remaining(im, record, pts, estimate)
            decision = site_profile_inventory.review(
                record,
                expected,
                lengths,
                patterns,
                scale,
                1.5 * max(weights),
                third,
                mask,
                proposal,
            )
            if decision is not None:
                return decision
        if check is None:
            if (
                blend_net is not None
                and record[0][2] <= third
                and (
                    mask.any()
                    or np.max(abs(np.sort(record[1][:2]) - expected))
                    <= np.ptp(expected) / 4
                )
            ):
                return blend.resolve(
                    mask,
                    im,
                    proposal or remaining(im, record, pts, estimate),
                    1.5 * max(weights),
                    bright,
                )
            return mask
        area, extra = check
        # The two verified lengths cannot rule out a genuine third object.
        if (
            record[0][2] > third
            and mask.any()
            and (area <= threshold or area >= 0.8 * typical)
        ):
            return mask
        return extra if area > threshold else np.zeros_like(mask)

    return review
