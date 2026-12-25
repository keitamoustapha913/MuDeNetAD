"""Recover alternative normal configurations when individual observations conflict."""

import numpy as np
import torch
from torch import nn


class CompletionNet(nn.Module):
    """Learn a distribution over complete arrangements from each visible slot."""

    def __init__(self, width, count):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, count))

    @staticmethod
    def inputs(parts):
        # The indicator identifies the visible slot even when all counts are zero.
        views = []
        for i, part in enumerate(parts):
            mask = np.zeros((len(part), len(parts)))
            mask[:, i] = 1
            views.append(
                np.concatenate(
                    [
                        mask,
                        *(
                            v if i == j else np.zeros_like(v)
                            for j, v in enumerate(parts)
                        ),
                    ],
                    axis=1,
                )
            )
        return torch.tensor(np.stack(views, axis=1), dtype=torch.float32)

    @classmethod
    def fit(cls, parts, seed):
        """Each part has shape [images, features]. The tuple is its own target."""
        states, ids = np.unique(
            np.concatenate(parts, axis=1), axis=0, return_inverse=True
        )
        x = cls.inputs(parts)
        labels = torch.tensor(ids, dtype=torch.long)
        torch.manual_seed(seed)
        model = cls(x.shape[-1], len(states))
        model.states = states
        opt = torch.optim.AdamW(model.parameters(), lr=0.015)
        for _ in range(400):
            rows = torch.randint(len(x), (256,))
            slots = torch.randint(len(parts), (256,))
            logits = model.net(x[rows, slots])
            loss = nn.functional.cross_entropy(logits, labels[rows])
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()

    @torch.no_grad()
    def alternatives(self, parts, visible=None):
        """Keep the closest plausible completions for every reliable observation."""
        views = self.inputs([np.asarray(v)[None] for v in parts])[0]
        prob = self.net(views).softmax(-1).numpy()
        if visible is not None:
            prob = prob[visible]
        if not len(prob):
            return self.states
        # A rare observation error should not outweigh recurring alternatives.
        supported = prob >= 0.1 * prob.max(1, keepdims=True)
        delta = np.abs(self.states - np.concatenate(parts))
        if visible is not None:
            delta = delta[:, np.repeat(visible, [len(part) for part in parts])]
        costs = delta.sum(1)
        best = np.where(supported, costs, np.inf).min(1)
        return self.states[(supported & (costs == best[:, None])).any(0)]
