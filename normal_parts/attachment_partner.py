"""Predict the hidden end of a connection from its visible partner."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


def observations(groups):
    for (a, i, _), (b, j, _) in zip(groups[::2], groups[1::2], strict=True):
        yield (0, len(a), len(b), j), i
        yield (1, len(b), len(a), i), j


@dataclass
class Partners:
    indices: dict
    network: nn.Module

    @torch.no_grad()
    def predict(self, key):
        index = self.indices.get(key)
        if index is None:
            return None
        values = self.network(torch.tensor(index))
        return int(values[: key[1]].argmax())

    @classmethod
    @torch.random.fork_rng(devices=[])
    def fit(cls, groups, checks, seed):
        train = list(observations(groups))
        valid = list(observations(checks))
        if not train or not valid:
            return None
        indices = {k: i for i, k in enumerate(sorted({k for k, _ in train}))}
        x = torch.tensor([indices[k] for k, _ in train])
        y = torch.tensor([i for _, i in train])
        sizes = torch.tensor([k[1] for k, _ in train])
        count = int(sizes.max())
        invalid = torch.arange(count)[None] >= sizes[:, None]
        torch.manual_seed(seed)
        network = nn.Sequential(
            nn.Embedding(len(indices), 16), nn.SiLU(), nn.Linear(16, count)
        )
        optimizer = torch.optim.AdamW(network.parameters(), lr=0.04)
        for _ in range(100):
            scores = network(x).masked_fill(invalid, -torch.inf)
            loss = nn.functional.cross_entropy(scores, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model = cls(indices, network.eval())
        # Reject unreliable keys rather than extrapolating to unseen pairings.
        for key in list(indices):
            targets = [i for k, i in train if key == k]
            prediction = model.predict(key)
            if targets.count(prediction) < 0.95 * len(targets):
                del indices[key]
        for rows in (train, valid):
            if np.mean([model.predict(k) == i for k, i in rows]) < 0.95:
                return None
        return model
