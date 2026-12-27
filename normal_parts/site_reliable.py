"""Estimate which local networks can independently recover a normal variant."""

import numpy as np
import torch
from torch import nn

from .site_variant import relevance


def patches(images):
    """Overlapping patch descriptors retain rare colors and strong edges."""
    x = torch.from_numpy(images).permute(0, 3, 1, 2)
    # Pool extrema and means over 16x16 patches, 8 pixels apart.
    blocks = [
        nn.functional.avg_pool2d(x, 16, 8),
        nn.functional.max_pool2d(x, 16, 8),
        -nn.functional.max_pool2d(-x, 16, 8),
    ]
    b, g, r = x[:, :3].unbind(1)
    chroma = torch.stack([r - g, g - b, r - b], 1)
    for channel in (chroma, x[:, :3] - x[:, 3:6]):
        blocks.extend(
            [
                nn.functional.max_pool2d(channel, 16, 8),
                -nn.functional.max_pool2d(-channel, 16, 8),
            ]
        )
    mean = nn.functional.avg_pool2d(x[:, :3], 4, 4)
    detail = nn.functional.unfold(mean, kernel_size=4, stride=2)
    return (
        torch.cat([*(v.flatten(2) for v in blocks), detail], 1)
        .transpose(1, 2)
        .contiguous()
    )


class Regional(nn.Module):
    def __init__(self, x, k):
        super().__init__()
        _, m, c = x.shape
        self.register_buffer("center", x.mean(0))
        self.register_buffer("scale", x.std(0).clamp_min(3))
        self.hidden = nn.Parameter(torch.randn(m, c, 24) / np.sqrt(c))
        self.output = nn.Parameter(torch.randn(m, 24, k) / np.sqrt(24))
        self.bias = nn.Parameter(torch.zeros(m, 24))
        self.offset = nn.Parameter(torch.zeros(m, k))

    def forward(self, x):
        z = ((x - self.center) / self.scale).clamp(-5, 5).transpose(0, 1)
        h = nn.functional.silu(z @ self.hidden + self.bias[:, None])
        return (h @ self.output).transpose(0, 1) + self.offset


def fit(train, labels, seed, steps=220):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        x = patches(train)
        y = torch.as_tensor(labels, dtype=torch.long)
        perm = torch.randperm(len(x))
        hold = perm[: len(x) // 4]
        ids = perm[len(hold) :]
        net = Regional(x[ids], int(labels.max()) + 1)
        opt = torch.optim.AdamW(net.parameters(), lr=0.009)
        for _ in range(steps):
            i = ids[torch.randint(len(ids), (32,))]
            p = net(x[i])
            loss = nn.functional.cross_entropy(
                p.transpose(1, 2), y[i, None].expand(-1, p.shape[1])
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = net(x[hold]).argmax(-1)
            accuracy = torch.stack(
                [
                    (pred[y[hold] == j] == j).float().mean(0)
                    if (y[hold] == j).any()
                    else torch.zeros(pred.shape[1])
                    for j in range(p.shape[-1])
                ]
            ).mean(0)
        return net.eval(), accuracy


@torch.no_grad()
def votes(prob, accuracy):
    top = prob.topk(2, -1)
    confidence = top.values[:, :, 0] - top.values[:, :, 1]
    vote = torch.zeros_like(prob).scatter_(
        2, top.indices[:, :, :1], confidence[:, :, None]
    )
    result = []
    for threshold in (0.8, 0.9, 0.95):
        weighted = vote * (accuracy[None, :, None] >= threshold)
        # Require a second group with strong support from at least two windows.
        support = weighted.topk(2, dim=1).values.mean(1)
        result.append(support.topk(2, dim=1).values[:, 1])
    return torch.stack(result, 1).numpy()


@torch.no_grad()
def predict(model, train, labels, query):
    net, accuracy = model
    prob = net(patches(query)).softmax(-1)
    scores = votes(prob, accuracy)
    w = relevance(train, labels).astype("f")
    # Downweight the variable edges of moving objects.
    confidence = nn.functional.interpolate(
        (prob.amax(-1) * accuracy).reshape(len(query), 1, 11, 11),
        size=(96, 96),
        mode="bilinear",
        align_corners=False,
    )[:, 0].numpy()
    fields = np.stack(
        [confidence, confidence * np.sqrt(w), np.broadcast_to(w, confidence.shape)], 1
    )
    print(
        "reliable", [(accuracy >= a).sum().item() for a in (0.8, 0.9, 0.95)], flush=True
    )
    return scores, fields
