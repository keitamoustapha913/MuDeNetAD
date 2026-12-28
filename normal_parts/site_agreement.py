"""Learn whether a patch and its context agree on the same healthy references."""

import numpy as np
import torch
from torch import nn

from .grid_context import describe


class Agreement:
    def __init__(self, train):
        self.center = train.mean(0)
        self.scale = train.std(0).clip(3)
        self.bank = (train - self.center) / self.scale

    def distances(self, grid):
        delta = self.bank - (grid - self.center) / self.scale
        return np.sqrt(np.mean(delta**2, axis=-1)).transpose(1, 2, 0).copy()

    @staticmethod
    def context(d):
        # Exclude the tested cell from both neighborhoods.
        table = np.pad(d.astype("d"), ((3, 2), (3, 2), (0, 0))).cumsum(0).cumsum(1)
        window = table[5:, 5:] - table[5:, :-5] - table[:-5, 5:] + table[:-5, :-5]
        near = window - d
        far = d.sum((0, 1), dtype="d") - window
        return [np.argpartition(z, 15, axis=-1)[..., :16] for z in (near, far)]

    @staticmethod
    def evidence(d, neighbors):
        # Compare typical local differences with the best matches allowed by context.
        base = d.mean(-1)
        scale = base + 0.01
        stats = []
        for selected in [d] + [np.take_along_axis(d, ids, -1) for ids in neighbors]:
            best = np.partition(selected, 3, axis=-1)[..., :4]
            stats.extend(
                [best.min(-1) / scale, best.mean(-1) / scale, selected.mean(-1) / scale]
            )
        stats.append(np.partition(d, 3, axis=-1)[..., :4].mean(-1))
        return np.stack(stats, -1)

    def pairs(self, grids):
        rows = []
        donor = self.distances(grids[-1])
        for i, grid in enumerate(grids):
            d = self.distances(grid)
            ids = self.context(d)
            # Move each cell by a nonzero offset in the same healthy image.
            shift = 1 + (i * 37) % (grid.shape[0] * grid.shape[1] - 1)
            moved = self.distances(
                np.roll(grid.reshape(-1, grid.shape[-1]), shift, axis=0).reshape(
                    grid.shape
                )
            )
            rows.append(
                np.stack(
                    [
                        self.evidence(d, ids),
                        self.evidence(donor, ids),
                        self.evidence(moved, ids),
                    ]
                )
            )
            donor = d
        return np.stack(rows)

    def features(self, im):
        d = self.distances(describe(im))
        ids = self.context(d)
        return np.stack(
            [
                self.evidence(d, ids),
                self.evidence(
                    d, [(z + len(self.bank) // 2) % len(self.bank) for z in ids]
                ),
            ]
        )


def fit(groups, seed, steps=600, *, mixed=False):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        batches = [
            torch.from_numpy(g.transpose(1, 0, 2, 3, 4).reshape(3, -1, 10))
            for g in groups
        ]
        net = scorer()
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for i in range(steps):
            rows = batches[i % len(batches)]
            scores = net(rows[:, torch.randint(rows.size(1), (512,))])
            loss = nn.functional.softplus(
                scores[0] - scores[1 : 3 if mixed else 2]
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def scores(x, nets):
    local = x[..., 1]
    near = x[..., 4] - local
    far = x[..., 7] - local
    return np.stack(
        [x[..., 9], local, near, far]
        + [net(torch.from_numpy(x)).squeeze(-1).numpy() for net in nets]
    )


def scorer():
    return nn.Sequential(
        nn.Linear(10, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
    )


def spatial_loss(logits):
    """Rank replacements against clean cells near the inspection cutoff."""
    # Each row has an original, a same-position donor and a displaced view.
    original, donor, moved = logits.unbind(1)
    k = max(1, round(original.size(1) / 10))
    # Smooth the frontier by averaging the toughest tenth.
    hard = original.topk(k).values.mean(1, keepdim=True)
    return (
        nn.functional.softplus(hard - moved).mean()
        + nn.functional.softplus(original - donor).mean()
    )


def spatial_fit(groups, seed, steps=600):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        batches = [torch.from_numpy(g.reshape(len(g), 3, -1, 10)) for g in groups]
        net = scorer()
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for i in range(steps):
            rows = batches[i % len(batches)]
            batch = rows[torch.randint(len(rows), (2,))]
            loss = spatial_loss(net(batch).squeeze(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()
