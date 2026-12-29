"""Transfer an unordered edit classifier between independently discovered inventories."""

import torch
from torch import nn
from torch.nn import functional as F

from . import site_set_edit as edits
from .peak_set import partition


def encode(groups, k, seed):
    """Learn a soft binary identity from healthy training groups only."""
    net = partition(groups[0][1][:, :k], seed)
    with torch.no_grad():
        return [
            (rows, net(torch.from_numpy(x)).sigmoid().numpy(), active)
            for rows, x, active in groups
        ]


class RelativeEdit(nn.Module):
    """Center the summed item representation on a collection's healthy sets."""

    def __init__(self):
        super().__init__()
        self.net = edits.EditNet(1)
        self.register_buffer("center", torch.zeros(16))

    def forward(self, x, active, reference=None):
        h = self.net.encode(x)
        center = (
            self.center
            if reference is None
            else self.net.encode(reference).sum(1).mean(0)
        )
        error = (h * active[..., None]).sum(1) - center
        logits = self.net.classify(error)
        point = self.net.locate(torch.cat([h, error[:, None] - h], -1)).squeeze(-1)
        return logits, point.masked_fill(~active, -torch.inf)

    @torch.no_grad()
    def calibrate(self, reference):
        self.center.copy_(self.net.encode(torch.from_numpy(reference)).sum(1).mean(0))
        return self


@torch.random.fork_rng(devices=[])
def fit(codes, seed, *, steps=500, shuffle=False):
    torch.manual_seed(seed)
    x = torch.from_numpy(codes)
    perm = torch.randperm(x.shape[0] * x.shape[1])
    if shuffle:
        x = x.flatten(0, 1)[perm].reshape_as(x)
    net = RelativeEdit()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    b = 64
    labels = torch.arange(4).repeat_interleave(b)
    inserted = torch.full((2 * b,), x.shape[1])
    for _ in range(steps):
        groups, active = edits.simulate(x, b)
        ref = groups[:b, :-1]
        logits, point = net(groups, active, ref)
        loss = F.cross_entropy(logits, labels) + F.cross_entropy(
            point[2 * b :], inserted
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval().calibrate(codes)


class BothOrders(nn.Module):
    """Average over the two arbitrary identity names in the destination."""

    def __init__(self, net, reference):
        super().__init__()
        from copy import deepcopy

        self.first = deepcopy(net).calibrate(reference)
        self.second = deepcopy(net).calibrate(1 - reference)

    def forward(self, x, active):
        a, p = self.first(x, active)
        b, q = self.second(1 - x, active)
        return (a + b) / 2, (p + q) / 2


def compare(source, target, k, seed, *, steps=500):
    """Hold count and surplus localization fixed to isolate replacement decisions."""
    import numpy as np

    train, val, test = target
    reference = train[1][:, :k]
    net = fit(source, seed, steps=steps)
    both = BothOrders(net, reference)
    labels, points = edits.classify(both, val, test, k)
    same = test[2].sum(1) == k
    results = {"symmetric": labels}
    for name, head in (
        ("absolute", edits.fit(source, seed, steps=steps)),
        ("relative", net.calibrate(reference)),
        (
            "shuffled",
            BothOrders(fit(source, seed, steps=steps, shuffle=True), reference),
        ),
    ):
        decision, _ = edits.classify(head, val, test, k)
        results[name] = decision

    expected = np.median(reference.sum(1))

    def distance(group):
        _, x, active = group
        return np.abs((x[..., 0] * active).sum(1) - expected)

    limit = distance(val)[val[2].sum(1) == k].max()
    results["soft_count"] = np.where(same, 3 * (distance(test) > limit), labels)
    results["count"] = np.where(same, 0, labels)
    return results, points
