"""Find a common landmark across discovered sizes and compare replacement extents."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from . import shared_patch_center as center
from . import shared_patch_family as family


def align(pattern):
    """Orient the more prominent end to the left and align its strongest column."""
    profile = pattern.mean(0)
    if profile.argmax() > len(profile) // 2:
        pattern = pattern[:, ::-1]
    k = len(pattern)
    start = int(pattern.mean(0).argmax())
    return cv.warpAffine(
        pattern, np.float32([[1, 0, k // 2 - start], [0, 1, 0]]), pattern.shape[::-1]
    )


def filters(patterns, steps=36):
    base = np.median([align(p) for p in patterns], axis=0)
    k = len(base)
    window = base[:, :k]
    rotations = np.stack(
        [
            cv.warpAffine(
                window,
                cv.getRotationMatrix2D((k // 2, k // 2), -i * 360 / steps, 1),
                (k, k),
                borderMode=cv.BORDER_REPLICATE,
            )
            for i in range(steps)
        ]
    )
    return torch.from_numpy(rotations)[:, None]


def locate(frames, kernels, count):
    k = kernels.shape[-1]
    kernels = kernels - kernels.mean((-2, -1), keepdim=True)
    kernels = kernels / kernels.square().sum((-1, -2), keepdim=True).sqrt().clamp_min(
        1e-6
    )
    result = []
    for batch in torch.from_numpy(frames)[:, None].split(12):

        def avg(x):
            return F.avg_pool2d(x, k, 1, k // 2)

        std = (avg(batch.square()) - avg(batch).square()).clamp_min(0)
        corr = F.conv2d(batch, kernels, padding=k // 2) / (k * (std + 0.005).sqrt())
        score, angle = corr.max(1)
        peaks = score.masked_fill(score != F.max_pool2d(score, k, 1, k // 2), -1)
        v, idx = peaks.flatten(1).topk(count + 1)
        y, x = idx // batch.shape[-1], idx % batch.shape[-1]
        a = angle.flatten(1).gather(1, idx)
        result.append(torch.stack([v, x, y, a * (360 / len(kernels))], -1))
    return torch.cat(result).numpy()


def examples(patterns, rows, count):
    # Project the strongest template column back into each training image.
    landmarks = [(p.mean(0).argmax(), len(p) // 2, 1) for p in patterns]
    return np.array(
        [
            [cv.invertAffineTransform(m) @ landmarks[j] for _, j, m, _ in r[:count]]
            for r in rows
        ],
        dtype="f",
    )


@torch.random.fork_rng(devices=[])
def detect(scan, nt, seed, steps=250):
    modes, patterns, frames, _, rows = scan
    count = sum(n for _, n in modes)
    torch.manual_seed(seed)
    k = len(patterns[0])
    x = torch.from_numpy(frames)[:, None]
    ids = [i for i, r in enumerate(rows[:nt]) if len(r) >= count]
    if not ids:
        raise ValueError("No complete sets for training")
    pts = examples(patterns, [rows[i] for i in ids], count)
    y, u = torch.meshgrid(
        torch.arange(x.shape[-2]), torch.arange(x.shape[-1]), indexing="ij"
    )
    coords = torch.stack([u, y], -1)
    distance = (
        (coords - torch.from_numpy(pts)[:, :, None, None]).square().sum(-1).amin(1)
    )
    pos = torch.nonzero(distance <= 1.0)
    neg = torch.nonzero(distance > (k / 3) ** 2)
    train = F.pad(x[ids, 0], (k // 2,) * 4)
    crops = train.unfold(1, k, 1).unfold(2, k, 1)
    net = torch.nn.Sequential(
        torch.nn.Conv2d(1, 32, k, padding=0), torch.nn.SiLU(), torch.nn.Conv2d(32, 1, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    for step in range(steps):
        idx = torch.cat([p[torch.randint(len(p), (128,))] for p in (pos, neg)])
        patches = crops[tuple(idx.T)][:, None].rot90(step % 4, (-1, -2))
        a, b = net(patches).flatten().chunk(2)
        loss = F.softplus(-a).mean() + F.softplus(b).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        output = []
        for batch in x.split(12):
            z = net(F.pad(batch, (k // 2,) * 4))[:, 0]
            peaks = z.masked_fill(z != F.max_pool2d(z, k, 1, k // 2), -1e4)
            v, idx = peaks.flatten(1).topk(count + 1)
            y, u = idx // batch.shape[-1], idx % batch.shape[-1]
            output.append(torch.stack([v, u, y], -1))
        return torch.cat(output).numpy()


def shortage(mass, peaks, count, nt, held):
    measurements = np.column_stack([mass, peaks[:, count - 1, 0]])
    scale = measurements[:nt].std(0).clip(min=1e-6)
    score = ((measurements - measurements[:nt].mean(0)) / scale).sum(1)
    return score < score[:held].min()


def replace(patterns, modes, source, target, affine, shape):
    """Align the brighter ends and show only the segment between outer tips."""
    patch = patterns[source]
    profile = patch.mean(0)
    anchor = int(profile.argmax())
    direction = 1 if anchor <= len(profile) // 2 else -1
    # The size measurement is centered in its training crop. Measure
    # distance to the far edge relative to the strongest column.
    ends = [
        modes[j][0] / 2
        + abs(int(patterns[j].mean(0).argmax()) - patterns[j].shape[1] // 2)
        for j in (source, target)
    ]
    lo, hi = sorted(ends)
    y, x = np.indices(shape)
    u = affine[0, 0] * x + affine[0, 1] * y + affine[0, 2]
    v = affine[1, 0] * x + affine[1, 1] * y + affine[1, 2]
    dist = (u - anchor) * direction
    return (dist > lo) & (dist <= hi) & (abs(v - len(patch) // 2) <= len(patch) / 4)


def review(scan, prob, mass, prior, truth, area, nt, held, seed, peaks=None):
    modes, patterns, frames, _, _rows = scan
    count = sum(n for _, n in modes)
    if peaks is None:
        peaks = [locate(frames, filters(patterns), count), detect(scan, nt, seed)]
    tests = [mass < mass[:held].min()] + [
        shortage(mass, p, count, nt, held) for p in peaks
    ]
    other = remaining(scan, area, nt)
    combined = other + mass
    tests.append(combined < combined[:held].min())
    visible = (prob[:, :, -1] < 0.5).sum(1).numpy()
    tests.append(tests[2] & (visible < count))
    tests.append(shortage(np.column_stack([mass, other]), peaks[1], count, nt, held))
    return compare(scan, prob, mass, prior, truth, area, held, tests)


def compare(scan, prob, mass, prior, truth, area, held, tests):
    groups = [[] for _ in range(2 * len(tests))]
    predictions = outlines(scan, prob, mass, prior, area, held, tests)
    for (label, gt), masks in zip(truth, predictions, strict=True):
        for group, mask in zip(groups, masks, strict=True):
            group.append((label, gt.sum(), (mask & gt).sum(), mask.sum()))
    return [center.summarize(group) for group in groups]


def outlines(scan, prob, mass, prior, area, held, tests):
    """Emit the whole and replacement-interval masks without using defect labels."""
    modes, patterns, _, _, rows = scan
    abundant = mass > mass[:held].max()
    _, _, conflict, change = family.alarms(prob, modes, held)
    for i, (base, _) in enumerate(prior, start=held):
        masks = [base] * (2 * len(tests))
        if not base.any():
            category = int(change[i].argmax())
            target = int(change[i].argmin())
            whole = np.zeros_like(area, dtype=bool)
            delta = np.zeros_like(whole)
            for j, (_, which, m, mask) in enumerate(rows[i]):
                if int(prob[i, j].argmax()) == category:
                    whole |= mask
                    if which != target:
                        delta |= replace(patterns, modes, which, target, m, area.shape)
            for j, small in enumerate(tests):
                if small[i]:
                    options = [area, area]
                elif abundant[i] or conflict[i]:
                    options = [
                        whole,
                        delta if delta.any() and not abundant[i] else whole,
                    ]
                else:
                    continue
                for index, region in enumerate(options):
                    masks[2 * j + index] = (
                        cv.resize(
                            region.astype("B"),
                            base.shape[::-1],
                            interpolation=cv.INTER_NEAREST,
                        )
                        > 0
                    )
        yield masks


def remaining(scan, area, nt):
    """Learn which amounts of residual texture stay stable beyond the best match."""
    from .shared_mobile_remainder import optimize

    modes, patterns, frames, _, rows = scan
    k = len(patterns[0])
    count = sum(n for _, n in modes)
    depth = cv.distanceTransform(area, cv.DIST_L2, 5)
    features = []
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k // 2, k // 2))
    for frame, row in zip(frames, rows, strict=True):
        used = np.zeros_like(area)
        for _, _, _, mask in row[: count - 1]:
            used[mask] = 1
        used = cv.dilate(used, kernel)
        hist = []
        for margin in [0, k // 2, k]:
            region = (depth > margin) & (used == 0)
            for x in [
                frame,
                cv.absdiff(frame, cv.blur(frame, (3, 3))),
                cv.blur(frame, (3, 3)),
            ]:
                values = (255 * x[region]).astype("B")
                hist.extend(np.bincount(values, minlength=256)[::-1].cumsum()[::-1])
        features.append(hist)
    values = np.array(features)
    mean = values[:nt].mean(0)
    keep = (mean > k) & (mean < area.sum() * 0.1)
    if not keep.any():
        return np.ones(len(values))
    normalized = values[:, keep] / mean[keep]
    return normalized @ optimize(normalized[:nt])


def results(state, scan, mass, prob, truth, n, k, nt, held, seed):
    modes, _patterns, _frames, _, rows = scan
    count = sum(qty for _, qty in modes)
    if not any(len(r) >= count for r in rows[:nt]):
        yield "no_complete_sets"
        return
    prior = list(center.predictions(state, n, k, [g.shape for _, g in truth]))
    scores = review(scan, prob, mass, prior, truth, state[1], nt, held, seed)
    names = ["material", "template", "neural", "remaining", "verified", "joint"]
    for i, score in enumerate(scores):
        yield f"{names[i // 2]} {'difference' if i % 2 else 'whole'} {score}"


def evaluate(state, row, valid_pts, data, valid, seed):
    scan, mass, nt, held = family.prepare(state, row, valid_pts, data, valid)
    if scan is None or mass is None:
        yield "no_family"
        return
    prob = family.classify(*family.descriptors(scan), scan[0], nt, seed, True)
    yield from results(state, scan, mass, prob, data[3], row[1], row[0], nt, held, seed)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in family.run(list(map(Path, sys.argv[1:])), evaluator=evaluate):
        print(line, flush=True)
