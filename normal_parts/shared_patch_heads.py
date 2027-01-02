"""Train competing local scores from normal photos with simulated edits."""

import torch
from torch import nn

from .shared_patch_tally import pairs


def simulate(x, seed):
    # Same dimensions and locations for both edit types.
    rng = torch.Generator().manual_seed(seed)
    images = []
    labels = []
    for width in (2, 4, 6):
        a, b = pairs(len(x), width, rng)
        row = torch.arange(len(x))[:, None]
        raw = x.transpose(1, 2)
        copied = raw.clone()
        copied[row, b] = raw[row, a]
        altered = raw.clone()
        shift = torch.randn(len(x), 1, 6, generator=rng) * torch.tensor(
            [20, 20, 20, 8, 8, 8]
        )
        altered[row, b] = (raw[row, b] + shift).clamp(0, 255)
        mask = torch.zeros(len(x), 576, dtype=torch.long)
        mask[row, b] = 1
        images.extend([copied.transpose(1, 2), altered.transpose(1, 2)])
        labels.extend([mask, mask * 2])
    return torch.cat(images), torch.cat(labels)


def features(errors, source, loss, amount, totals):
    # First 32 rows provide the healthy distribution for these measurements.
    moved = (source != torch.arange(source.shape[1])).float()[:, None]
    count = totals.float()[:, None, None].expand_as(moved)
    raw = torch.cat([errors.square(), moved, loss, amount[:, None], count], 1)
    raw = (raw / raw[:32].mean(0).clamp_min(0.05)).log1p().unflatten(2, (24, 24))
    measures = [raw]
    for width in (3, 7):
        measures.append(
            nn.functional.avg_pool2d(raw, width, 1, width // 2, count_include_pad=False)
        )
    return torch.cat(measures, 1).flatten(2).transpose(1, 2).contiguous()


def train(x, y, classes, seed):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        x = x.flatten(0, 1)
        y = y.flatten()
        groups = [torch.where(y == kind)[0] for kind in range(3)]
        net = nn.Sequential(
            nn.Linear(x.shape[-1], 32), nn.SiLU(), nn.Linear(32, classes)
        )
        opt = torch.optim.Adam(net.parameters(), lr=0.004)
        for _ in range(320):
            ids = torch.cat(
                [
                    idx[torch.randint(len(idx), (size,))]
                    for idx, size in zip(groups, (512, 256, 256))
                ]
            )
            logits = net(x[ids])
            loss = nn.functional.cross_entropy(logits, y[ids].clamp_max(classes - 1))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


@torch.no_grad()
def maps(net, x):
    logits = net(x)
    odds = logits[:, :, 1:] - logits[:, :, :1]
    return (odds * 0.5).clamp(-12, 12).exp().transpose(1, 2).unflatten(2, (24, 24))
