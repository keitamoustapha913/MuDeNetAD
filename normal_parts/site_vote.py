"""Learn regional variant votes from normal image appearance clusters."""

import numpy as np
import torch
from torch import nn

from .site_variant import relevance


def fit(train, labels, seed, steps=600):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        k = int(labels.max()) + 1
        net = nn.Sequential(
            nn.Conv2d(9, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, k, 3, padding=1),
        )
        x = torch.from_numpy(train).permute(0, 3, 1, 2) / 64
        y = torch.as_tensor(labels, dtype=torch.long)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            i = torch.randint(len(x), (24,))
            a, b = torch.randint(0, train.shape[1] - 24 + 1, (2,))
            z = net(x[i, :, a : a + 24, b : b + 24])[:, :, 3:-3, 3:-3]
            loss = nn.functional.cross_entropy(
                z, y[i, None, None].expand(-1, *z.shape[2:])
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, train, labels, query):
    prior = np.bincount(labels) / len(labels)
    weight = relevance(train, labels)
    scores = []
    masks = []
    for batch in np.array_split(query, (len(query) + 7) // 8):
        x = torch.from_numpy(batch).permute(0, 3, 1, 2) / 64
        logits = (
            net(x)
            - torch.tensor(np.log(prior), dtype=torch.float32)[None, :, None, None]
        )
        prob = logits.softmax(1)
        top, winner = prob.topk(2, dim=1)
        conf = top[:, 0] - top[:, 1]
        evidence = torch.zeros_like(prob).scatter_(1, winner[:, :1], conf[:, None])
        raw = evidence.mean((2, 3))
        peak = nn.functional.avg_pool2d(evidence, 5, stride=1).amax((2, 3))
        portion = (evidence > 0.8).float().mean((2, 3))
        scores.append(
            torch.stack(
                [stat.topk(2).values[:, 1] for stat in (raw, peak, portion)], 1
            ).numpy()
        )
        full = nn.functional.interpolate(
            conf[:, None], scale_factor=2, mode="bilinear", align_corners=False
        )[:, 0].numpy()
        masks.append(
            np.stack(
                [
                    full,
                    full * np.sqrt(weight),
                    np.repeat(weight[None], len(batch), axis=0),
                ],
                1,
            )
        )
    return np.concatenate(scores), np.concatenate(masks).astype("f")
