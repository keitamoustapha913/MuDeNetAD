"""Learn a patch discriminator using extreme healthy examples at every scale."""

import numpy as np
import torch
from torch import nn

from .site_chroma_rank import copies, inputs


class ContrastNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 8, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, 1, 3, padding=1),
        )

    def forward(self, x):
        return self.layers(x.amax(1).permute(0, 3, 1, 2).log1p())


def extremes(model, train):
    """Sample each normal image at its largest response for each scale."""
    result = []
    for image in train:
        z = inputs(image, model.mean, model.scale)
        strongest = np.where(model.core[..., None], z.max(0), -np.inf)
        for peak in strongest.reshape(-1, 3).argmax(0):
            y, x = divmod(int(peak), model.core.shape[1])
            result.append(z[:, y - 3 : y + 4, x - 3 : x + 4].copy())
    return torch.from_numpy(np.stack(result))


@torch.random.fork_rng(devices=[])
def fit_contrast(model, train, seed, *, hard=True):
    torch.manual_seed(seed)
    paired = torch.cat(
        [copies(model, train, seed), copies(model, train, seed + 1, small=True)]
    )
    negatives = extremes(model, train) if hard else paired[:, 0]
    net = ContrastNet()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(400):
        matched, moved = paired[torch.randint(len(paired), (48,))].unbind(1)
        extra = negatives[torch.randint(len(negatives), (48,))]
        scores = net(torch.cat([matched, moved, extra]))[:, 0, 3, 3]
        before, after, normal = scores.chunk(3)
        loss = (
            nn.functional.softplus(before - after)
            + nn.functional.softplus(normal - after)
        ).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval()
