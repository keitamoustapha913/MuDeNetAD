"""Find incompatible regions using cross-photo correlations of distant patches."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class DistantPairs:
    mean: np.ndarray
    transform: np.ndarray
    partners: np.ndarray
    left: np.ndarray
    right: np.ndarray
    corr: np.ndarray

    @classmethod
    def learn(cls, bank, neighbors=8, radius=2):
        n, h, w, d = bank.shape
        data = bank.reshape(n, h * w, d).astype("f")
        mean = data.mean(0)
        x = data - mean
        cov = np.einsum("nid,nie->ide", x, x) / n
        eig, u = np.linalg.eigh(cov)
        transform = (u / np.sqrt(eig.clip(0) + 4)[:, None, :]) @ u.transpose(0, 2, 1)
        z = np.einsum("nid,ide->nie", x, transform)
        cross = (
            (z.reshape(n, -1).T @ z.reshape(n, -1) / n)
            .reshape(h * w, d, h * w, d)
            .transpose(0, 2, 1, 3)
        )
        coords = np.indices((h, w)).reshape(2, -1).T
        near = np.abs(coords[:, None] - coords).max(-1) <= radius
        if neighbors < 1 or (~near).sum(1).min() < neighbors:
            raise ValueError("Insufficient distant cells")
        strength = np.square(cross).sum((2, 3))
        strength[near] = -np.inf
        partners = np.argsort(-strength, axis=1)[:, :neighbors]
        links = cross[np.arange(h * w)[:, None], partners]
        left, s, right = np.linalg.svd(links, full_matrices=False)
        return cls(
            mean,
            transform,
            partners,
            left[..., 0],
            right[..., 0, :],
            s[..., 0].clip(0, 0.995),
        )

    def features(self, grids):
        x = grids.reshape(len(grids), *self.mean.shape) - self.mean
        z = np.einsum("nid,ide->nie", x, self.transform)
        a = np.einsum("nid,ikd->nik", z, self.left)
        b = np.einsum("nikd,ikd->nik", z[:, self.partners], self.right)
        c = np.broadcast_to(self.corr, a.shape)
        delta = np.abs(a - b) / np.sqrt(2 * (1 - c))
        local = np.linalg.norm(z, axis=-1)
        return np.stack(
            [
                c,
                np.log1p(abs(a)),
                np.log1p(abs(b)),
                np.log1p(delta),
                np.sign(a * b),
                np.broadcast_to(np.log1p(local)[..., None], a.shape),
            ],
            -1,
        ).astype("f")


def swaps(grids, seed, width=4):
    n, h, w, _ = grids.shape
    if n < 2 or not 0 < width < min(h, w):
        raise ValueError("Need distinct donors and a partial block")
    rng = np.random.default_rng(seed)
    donor = (np.arange(n) + rng.integers(1, n, size=n)) % n
    y, x = np.indices((h, w))
    dy = y - rng.integers(h - width + 1, size=(n, 1, 1))
    dx = x - rng.integers(w - width + 1, size=(n, 1, 1))
    mask = (dy >= 0) & (dy < width) & (dx >= 0) & (dx < width)
    return np.where(mask[..., None], grids[donor], grids), mask, donor


class SwapNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge = nn.Sequential(
            nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 8), nn.SiLU()
        )
        self.vote = nn.Sequential(nn.Linear(16, 12), nn.SiLU(), nn.Linear(12, 1))

    def forward(self, x):
        z = self.edge(x)
        return self.vote(torch.cat([z.mean(-2), z.amax(-2)], -1)).squeeze(-1)


def examples(model, grids, seed, *, spatial=False, relocate=False):
    moved, mask, donor = swaps(grids, seed)
    clean = model.features(grids)
    source = mask
    if relocate:
        # Keep each donor patch intact, but move it to a different grid position.
        _, source, _ = swaps(grids, seed + 100)
        moved[mask] = grids[donor][source]
    edited = model.features(moved)
    hit = mask.reshape(len(mask), -1)
    pairs = [clean[donor][source.reshape(hit.shape)], edited[hit]]
    if spatial:
        # Draw other positions in this same edited photo, including affected peers.
        rng = np.random.default_rng(seed)
        sampled = np.stack(
            [rng.choice(np.flatnonzero(~row), row.sum(), replace=True) for row in hit]
        )
        pairs.append(
            edited[np.arange(len(hit))[:, None], sampled].reshape(pairs[0].shape)
        )
    return torch.from_numpy(np.stack(pairs, 1))


@torch.random.fork_rng(devices=[])
def fit(groups, seed, steps=350):
    torch.manual_seed(seed)
    net = SwapNet()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
    for step in range(steps):
        group = groups[step % len(groups)]
        batch = group[torch.randint(len(group), (128,))]
        intact, changed, *other = net(batch).unbind(1)
        loss = nn.functional.softplus(intact - changed).mean()
        if other:
            loss = 0.5 * (loss + nn.functional.softplus(other[0] - changed).mean())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval()


@torch.no_grad()
def scores(features, nets):
    x = torch.from_numpy(features)
    return np.stack(
        [
            features[..., 5].mean(-1),
            features[..., 3].mean(-1),
            *[net(x).numpy() for net in nets],
        ]
    )
