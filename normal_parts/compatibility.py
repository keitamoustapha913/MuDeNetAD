"""Learn directional predictions between categorical component observations."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class Compatibility:
    # Each table is the neural prediction for every possible source code.
    tables: dict
    roles: int

    @classmethod
    def learn(cls, rows, seed, *, exchangeable=False):
        rows = np.asarray(rows)
        if (
            rows.ndim != 2
            or not np.issubdtype(rows.dtype, np.integer)
            or (rows < 0).any()
        ):
            raise ValueError("Expected a matrix of nonnegative integer codes")
        n, roles = rows.shape
        if exchangeable and roles != 2:
            raise ValueError("Exchangeable observations must be pairs")
        if n < 10 or roles < 2:
            return None
        # Split images before adding alternative orderings of the same pair.
        check, train = np.split(np.random.default_rng(seed).permutation(rows), [n // 5])
        if exchangeable:
            train = np.vstack((train, train[:, ::-1]))
            check = np.vstack((check, check[:, ::-1]))
        width = int(rows.max()) + 1
        edges = [(i, j) for i in range(roles) for j in range(roles) if i != j]
        src, dst = np.array(edges).T
        x = torch.tensor(train[:, src], dtype=torch.long)
        y = torch.tensor(train[:, dst], dtype=torch.long)
        # One embedding per source role, with a separate decoder for each target.
        source_ids = torch.as_tensor(src, dtype=torch.long)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            encoder = nn.Embedding(roles * width, 16)
            decoder = nn.Parameter(torch.randn(len(edges), 16, width) * 0.1)
            opt = torch.optim.Adam([encoder.weight, decoder], lr=0.05)
            for _ in range(80):
                features = encoder.weight.view(roles, width, 16)[source_ids]
                logits = features @ decoder
                scores = logits[torch.arange(len(edges)), x]
                loss = nn.functional.cross_entropy(scores.flatten(0, 1), y.flatten())
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                features = encoder.weight.view(roles, width, 16)[source_ids]
                predictions = (features @ decoder).argmax(-1).numpy()
        tables = {}
        for (i, j), table in zip(edges, predictions, strict=True):
            count = np.bincount(train[:, i], minlength=width)
            table[count < 2] = -1
            observed = check[:, j]
            accuracy = np.mean(table[check[:, i]] == observed)
            baseline = np.bincount(observed).max() / len(observed)
            if accuracy >= 0.9 and accuracy - baseline >= 0.15:
                tables[i, j] = table
        # Require mutual evidence before blaming either component.
        tables = {edge: t for edge, t in tables.items() if edge[::-1] in tables}
        return cls(tables, roles) if tables else None

    def expected(self, row, target):
        return {
            int(t[row[i]])
            for (i, j), t in self.tables.items()
            if j == target and 0 <= row[i] < len(t) and t[row[i]] >= 0
        }

    def accepts(self, rows):
        rows = np.asarray(rows)
        if rows.ndim == 0 or rows.shape[-1] != self.roles:
            raise ValueError("Unexpected number of roles")
        accepted = np.ones(rows.shape[:-1], dtype=bool)
        for (i, j), table in self.tables.items():
            source = rows[..., i]
            valid = (source >= 0) & (source < len(table))
            predicted = table[np.clip(source, 0, len(table) - 1)]
            accepted &= valid & (predicted >= 0) & (predicted == rows[..., j])
        return accepted[()]
