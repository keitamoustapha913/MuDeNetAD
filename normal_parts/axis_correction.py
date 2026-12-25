"""Learn missing and excess intervals from corrupted normal endpoint pairs."""

import numpy as np
import torch
from torch import nn


class IntervalNet(nn.Module):
    def __init__(self, width, context):
        super().__init__()
        self.width = width
        self.context = context
        self.net = nn.Sequential(
            nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
        )

    def forward(self, observed, position):
        own = observed.float() / self.width
        peer = own.flip(1) if self.context else torch.zeros_like(own)
        point = position.float() / self.width
        return self.net(torch.stack([own, peer, point, point - own], -1) * 5).squeeze(
            -1
        )

    @classmethod
    def learn(cls, normal, width, seed, *, context=True, steps=800):
        torch.manual_seed(seed)
        x = torch.tensor(normal, dtype=torch.long)
        net = cls(width, context)
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(steps):
            batch = x[torch.randint(len(x), (512,))]
            first = torch.randint(2, (512,))
            order = torch.stack([first, 1 - first], 1)
            truth = batch.gather(1, order)
            altered = truth.clone()
            # Leave half intact. Exchange one endpoint or shorten it.
            altered[:128, 0] = truth[:128, 1]
            altered[128:256, 0] = (
                truth[128:256, 0] * torch.rand(128) * 0.85
            ).long() + int(width * 0.1)
            pos = torch.randint(width, (512, 2))
            target = (pos < truth) != (pos < altered)
            output = net(altered, pos)
            loss = nn.functional.binary_cross_entropy_with_logits(
                output, target.float(), pos_weight=torch.tensor(4.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()

    @torch.no_grad()
    def intervals(self, observed):
        points = torch.arange(self.width)[:, None].expand(-1, 2)
        pair = torch.tensor(observed).expand_as(points)
        mask = self(pair, points).T.numpy() > 0
        result = []
        for i, row in enumerate(mask):
            transitions = np.diff(np.r_[0, row, 0])
            result.extend(
                (i, int(a), int(b))
                for a, b in zip(
                    np.flatnonzero(transitions == 1),
                    np.flatnonzero(transitions == -1),
                    strict=True,
                )
            )
        return result
