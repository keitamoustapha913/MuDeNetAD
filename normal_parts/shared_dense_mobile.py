"""Learn to recognize inventory changes by editing healthy sets of detections."""

import torch
from torch import nn


def edits(scores, types):
    """Simulate a removal, insertion or replacement, retaining ranked distractors."""
    n = types.shape[-1]
    normal = torch.cat((scores, types), -1)
    rows = [normal[:, : n + 1]]
    labels = [torch.zeros(len(scores), dtype=torch.long)]
    ids = types.argmax(-1)
    for i in range(n):
        removed = torch.cat((normal[:, :i], normal[:, i + 1 :]), 1)
        added = torch.cat(
            (normal[:, : i + 1], normal[:, i : i + 1], normal[:, i + 1 : n]), 1
        )
        other = (ids[:, :n] != ids[:, i, None]).long().argmax(1)
        swapped = normal[:, : n + 1].clone()
        swapped[:, i, 2:] = types[torch.arange(len(types)), other]
        rows.extend([removed, added, swapped])
        labels.extend(torch.full((len(scores),), j) for j in (1, 2, 3))
    return torch.cat(rows), torch.cat(labels)


def features(x):
    return torch.cat((x[:, -2:, :2].flatten(1), x[:, :-1, 2:].sum(1)), 1)


@torch.random.fork_rng(devices=[])
def train_editor(scores, types, seed):
    torch.manual_seed(seed)
    rows, y = edits(scores, types)
    x = features(rows)
    center, scale = x.mean(0), x.std(0).clamp_min(0.1)
    net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.SiLU(), nn.Linear(32, 4))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(250):
        loss = nn.functional.cross_entropy(
            net((x - center) / scale), y, weight=y.bincount().float().reciprocal()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), center, scale


@torch.no_grad()
def classify(model, scores, types, nhealthy):
    net, center, scale = model
    x = features(torch.cat((scores, types), -1)[:, : types.shape[-1] + 1])
    out = net((x - center) / scale)
    margin, kind = (out[:, 1:] - out[:, :1]).max(1)
    return torch.where(margin > margin[:nhealthy].max().clamp_min(0), kind + 1, 0)


def distances(x, ntrain):
    """Leave the entire query photo out of its nearest healthy match."""
    n = x.shape[1] - 2
    bank = x[:ntrain, :n].flatten(0, 1)
    d = torch.cdist(x.flatten(0, 1), bank).reshape(len(x), n + 2, ntrain, n)
    i = torch.arange(ntrain)
    d[i, :, i, :] = torch.inf
    return d.amin((2, 3))


def verify(pred, scores, types, ntrain, held):
    """Require supporting appearance evidence before outlining a whole enclosure."""
    n = types.shape[-1]
    d = scores[:, :, 1]
    known = d[:held, :n].max()
    confident = types[:, :n].amax(2).amin(1)
    result = pred.clone()
    result[(pred == 1) & (d[:, n - 1] <= known)] = 0
    result[(pred == 2) & (d[:, n] > known)] = 0
    result[(pred == 3) & (confident < confident[:ntrain].min())] = 0
    return result
