"""Train a convolutional control using artificial jumps and thickness edits."""

import numpy as np
import torch
from torch import nn


@torch.random.fork_rng(devices=[])
def synth(samples, d, seed):
    torch.manual_seed(seed)
    length = 6 * d + 1
    x = torch.tensor(
        np.concatenate(
            [
                np.lib.stride_tricks.sliding_window_view(z, length, axis=0)[::d]
                for z in samples
                if len(z) >= length
            ]
        ),
        dtype=torch.float32,
    )
    net = nn.Sequential(
        nn.Conv1d(2, 16, 5, padding=2),
        nn.SiLU(),
        nn.Conv1d(16, 16, 5, padding=2),
        nn.SiLU(),
        nn.Conv1d(16, 1, 3, padding=1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    grid = torch.arange(length)
    for _ in range(600):
        a = x[torch.randint(len(x), (64,))].clone()
        mid = torch.randint(d, length - d, (64, 1))
        span = abs(grid - mid) <= torch.randint(0, 2 * d + 1, (64, 1))
        gap = torch.rand(64, 1) < 0.5
        edit = torch.rand(64, 1) < 0.75
        change = torch.rand(64, 1) < 0.7
        amount = torch.rand(64, 1) * 0.4 + 0.6
        a[:, 1] = torch.where(
            span & edit & change,
            torch.where(gap, (a[:, 1] - amount).clamp_min(-1), a[:, 1] + amount),
            a[:, 1],
        )
        a[:, 0] += (
            (grid == mid)
            * change
            * torch.sign(torch.randn(64, 1))
            * (0.3 + torch.rand(64, 1) * 0.8)
        )
        y = torch.where(edit, span, grid == mid) & change
        loss = nn.functional.binary_cross_entropy_with_logits(net(a)[:, 0], y.float())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def logits(z, net):
    return net(torch.tensor(z.T[None], dtype=torch.float32))[0, 0].numpy()
