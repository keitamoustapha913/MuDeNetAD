"""Learn to combine independent patch matches and shared healthy references."""

from dataclasses import dataclass

import torch
from torch import nn

from .shared_predictive_groups import SIDE, links


def distances(query, bank, paired):
    """For edited training photos exclude the corresponding clean source."""
    d = (
        torch.cdist(query.transpose(0, 1), bank.transpose(0, 1))
        .transpose(0, 1)
        .square()
    )
    if paired:
        if len(query) != len(bank):
            raise ValueError("Expected one query per source")
        d.diagonal(dim1=0, dim2=2).fill_(torch.inf)
    return d


def evidence(bank, query, weights, paired=False):
    pool = (weights / weights.sum(0).clamp_min(0.01)).T
    # Exclude after pooling to avoid zero membership times infinity.
    d = distances(query, bank, False) / bank.size(-1)
    shared = pool @ d
    means = distances(pool @ query, pool @ bank, paired)
    if paired:
        for matrix in (d, shared):
            matrix.diagonal(dim1=0, dim2=2).fill_(torch.inf)
    chosen = shared.argmin(-1)[:, weights.argmax(-1)]
    return torch.stack(
        [
            query.square().mean(-1),
            d.amin(-1),
            (query - links(weights) @ query).square().mean(-1),
            d.gather(2, chosen.unsqueeze(-1)).squeeze(-1),
            shared.amin(-1) @ weights.T,
            means.amin(-1) @ weights.T,
        ],
        -1,
    )


def simulate(x, weights, seed):
    """Alternate rectangles and learned groups, shifting or transplanting them."""
    rng = torch.Generator().manual_seed(seed)
    coords = torch.cartesian_prod(torch.arange(SIDE), torch.arange(SIDE))
    groups = weights.argmax(1)
    edited = x.clone()
    masks = []
    for j, image in enumerate(edited):
        if j % 2:
            mask = groups == groups[torch.randint(len(groups), (1,), generator=rng)]
        else:
            center = torch.randint(SIDE, (2,), generator=rng)
            radius = torch.randint(1, 6, (2,), generator=rng)
            mask = ((coords - center).abs() < radius).all(1)
        donor = (j + int(torch.randint(1, len(x), (1,), generator=rng))) % len(x)
        if j % 4 < 2:
            image[mask] += 3 * x[donor, torch.randint(len(groups), (1,), generator=rng)]
        else:
            image[mask] = x[donor, mask]
        masks.append(mask)
    return edited, torch.stack(masks)


@dataclass
class Memory:
    bank: torch.Tensor
    weights: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def learn(cls, x, w, edited, mask):
        clean = evidence(x, x, w, True)
        scale = clean.quantile(0.99, dim=0).clamp_min(0.001)
        memory = cls(x, w, scale)
        samples = torch.cat([clean, evidence(x, edited, w, True)]) / scale
        return memory, (samples, torch.cat([torch.zeros_like(mask), mask]))

    def compare(self, query):
        return evidence(self.bank, query, self.weights) / self.scale


def features(scores):
    cells = scores.log1p()
    maps = cells.transpose(1, 2).reshape(len(cells), -1, SIDE, SIDE)
    fields = [cells]
    for k in (3, 7):
        avg = nn.functional.avg_pool2d(maps, k, 1, k // 2, count_include_pad=False)
        fields.append(avg.flatten(2).transpose(1, 2))
    return torch.cat(fields, -1)


@torch.random.fork_rng(devices=[])
def train(samples, seed, steps=250):
    torch.manual_seed(seed)
    scores, labels = map(torch.cat, zip(*samples))
    data = features(scores)
    pools = [data[~labels], data[labels]]
    model = nn.Sequential(nn.Linear(data.size(-1), 24), nn.SiLU(), nn.Linear(24, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    target = torch.arange(512) >= 256
    for _ in range(steps):
        batch = torch.cat([p[torch.randint(len(p), (256,))] for p in pools])
        loss = nn.functional.binary_cross_entropy_with_logits(
            model(batch).flatten(), target.float()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval().requires_grad_(False)
