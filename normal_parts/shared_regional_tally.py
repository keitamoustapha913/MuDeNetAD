"""Find regions whose mixture of patch types disagrees with a healthy reference."""

import torch

from .shared_tally_gate import limit


def pooled(p, side):
    b, n, c = p.shape
    w = int(n**0.5) // side
    return p.reshape(b, side, w, side, w, c).mean((2, 4)).flatten(1, 2)


def closest(train, q, k=8):
    d = torch.cdist(q.transpose(0, 1), train.transpose(0, 1))
    return d.topk(k, largest=False).indices.transpose(0, 1)


def discrepancy(train, q, index):
    # Compare each region with its matched reference distribution.
    site = torch.arange(train.shape[1])[None, :, None]
    expected = train[index, site].mean(2)
    variation = train.std(0).clamp_min(0.005)
    return ((q - expected) / variation).square().sum(2)


def inspect(reference, query, mode, n=64):
    # First n query photos are healthy training examples for scale calibration.
    profile = pooled(reference, 1)
    whole = closest(profile, pooled(query, 1))
    signals = []
    for side in (1, 2, 4, 8):
        normal = pooled(reference, side)
        current = pooled(query, side)
        if mode == "independent":
            idx = closest(normal, current)
        else:
            idx = whole.expand(-1, side**2, -1)
        error = discrepancy(normal, current, idx)
        ratio = error / error[:n].mean(0).clamp_min(0.01)
        peak = ratio.flatten(1).amax(1)
        strength = peak / peak[:n].median().clamp_min(0.01)
        signals.append((strength, ratio.reshape(-1, side, side)))
        if mode == "global":
            break
    scores = torch.stack([s for s, _ in signals], 1)
    winning = scores.argmax(1)
    maps = torch.zeros(len(query), 24, 24)
    for i, (_, ratio) in enumerate(signals):
        width = 24 // ratio.shape[1]
        use = winning == i
        maps[use] = ratio[use].repeat_interleave(width, 1).repeat_interleave(width, 2)
    return scores.amax(1)[n:], maps[n:]


def support(reference, query, region):
    # For scarce material use its expected footprint. For excess use the observed one.
    mean = reference.mean(0)
    inside = region.flatten(1).float()
    shift = ((query - mean) * inside[:, :, None]).sum(1)
    scale = (inside @ reference.std(0).square()).clamp_min(0.005).sqrt()
    weight = shift / scale
    footprint = weight.neg().relu() @ mean.T + (weight.relu()[:, None] * query).sum(2)
    return (footprint * inside).reshape_as(region)


def outlines(score, regions, reference, query, n):
    # Compare a complete suspect region with the cells that changed most inside it.
    region = regions > regions.amax((1, 2), keepdim=True) * 0.5
    variation = reference.std(0).clamp_min(0.005)
    changed = (
        ((query - reference.mean(0)) / variation).square().sum(2).reshape(-1, 24, 24)
    )
    changed = changed * region
    cells = changed > changed.amax((1, 2), keepdim=True) * 0.1
    footprint = support(reference, query, region)
    material = footprint > footprint.amax((1, 2), keepdim=True) * 0.5
    alert = score[n:] > limit(score[:n])
    return alert, {
        k: (x[n:], m[n:], m[n:] & alert[:, None, None])
        for k, x, m in [
            ("region", regions, region),
            ("cells", changed, cells),
            ("material", footprint, material),
        ]
    }
