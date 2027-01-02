"""Learn local damage from synthetic erasures of recurring mobile patches."""

import numpy as np
import torch
from torch import nn

from .shared_mobile_templates import crops


def erase(parts):
    n, w, _ = parts.shape
    axis = torch.linspace(-1, 1, w)
    y, x = torch.meshgrid(axis, axis, indexing="ij")

    def draw():
        return torch.rand(n, 1, 1)

    angle = draw() * (2 * torch.pi)
    along = x * angle.cos() + y * angle.sin()
    across = y * angle.cos() - x * angle.sin()
    removed = (along > draw() * 0.8 - 0.4) & (across.abs() < 0.15 + draw() * 0.65)
    changed = torch.where(removed, parts * draw() * 0.4 + draw() * 0.35, parts)
    return changed, (parts - changed).abs() > 0.2


@torch.random.fork_rng(devices=[])
def train(patches, count, seed):
    torch.manual_seed(seed)
    w = patches.shape[-1]
    bank = torch.tensor(patches, dtype=torch.float32) / 255
    pos = bank[:, :count].reshape(-1, w, w)
    neg = bank[:, count:].reshape(-1, w, w)
    net = nn.Sequential(
        nn.Flatten(),
        nn.Linear(w * w, 96),
        nn.ReLU(),
        nn.Linear(96, 96),
        nn.ReLU(),
        nn.Linear(96, w * w + 1),
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    for _ in range(500):
        clean = pos[torch.randint(len(pos), (48,))]
        bad, target = erase(clean)
        other = neg[torch.randint(len(neg), (24,))]
        data = torch.cat([bad, clean[:24], other])
        labels = torch.cat([target, torch.zeros_like(target)]).flatten(1).float()
        output = net(data - 0.5)
        loss = nn.functional.binary_cross_entropy_with_logits(
            output[:, 0], labels.amax(1)
        )
        loss += nn.functional.binary_cross_entropy_with_logits(
            output[:, 1:], labels, pos_weight=torch.tensor(5.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, patches):
    data = torch.tensor(patches, dtype=torch.float32) / 255
    scores = []
    maps = []
    for i in range(4):
        out = net(torch.rot90(data.flatten(0, 1), i, (1, 2)) - 0.5)
        scores.append(out[:, 0].reshape(data.shape[:2]))
        maps.append(torch.rot90(out[:, 1:].reshape(data.shape), -i, (2, 3)))
    return torch.stack(scores).mean(0).numpy(), torch.stack(maps).mean(0).numpy() > 0


def local(shape, row, score, masks, limit):
    result = np.zeros(shape, bool)
    r = masks.shape[-1] // 2
    for (x, y, c), s, mask in zip(row, score, masks, strict=True):
        if c >= 0 and s > limit:
            x, y = int(x), int(y)
            result[y - r : y + r + 1, x - r : x + r + 1] |= mask
    return result


def warnings(search, images, n, m, seed):
    """Use lower-ranked matches as negatives, inspect only expected objects."""
    points, _ = search.observe(images)
    k = search.count
    patches = crops(images, points, len(search.template) // 2)
    net = train(patches[:n], k, seed)
    scores, masks = predict(net, patches[:, :k])
    area = masks.sum((2, 3))
    start = n + m
    limits = (scores[:start].max(), area[n:start].max(), area[:start].max())
    for i in range(start, len(images)):
        yield tuple(
            local(images[i].shape, points[i, :k], values[i], masks[i], limit)
            for values, limit in zip((scores, area, area), limits, strict=True)
        )


def variants(prior, score, validation, area):
    return {
        "prior": prior,
        "score": score if score.any() else prior,
        "validation": validation if validation.any() else prior,
        "fill": prior if prior.any() else area,
        "replace": area if area.any() else prior,
    }
