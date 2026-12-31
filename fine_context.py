"""Learn fine local changes relative to healthy appearance and neighborhood."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def tiles(image):
    h, w = image.shape[:2]
    pad = cv.copyMakeBorder(image, 0, -h % 3, 0, -w % 3, cv.BORDER_REPLICATE)
    return cv.resize(
        pad, (pad.shape[1] // 3, pad.shape[0] // 3), interpolation=cv.INTER_AREA
    )


def corrupt(clean):
    n, c, h, w = clean.shape
    grid = torch.stack(torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij"))
    center = torch.rand(n, 2, 1, 1) * torch.tensor([h, w])[None, :, None, None]
    radius = torch.exp(torch.rand(n, 2, 1, 1) * 2.5)
    distance = (((grid - center) / radius).square().sum(1, keepdim=True)).sqrt()
    alpha = ((1 - distance) * (2 + torch.rand(n, 1, 1, 1) * 8) + 0.5).clamp(0, 1)
    tone = torch.randn(n, 1, 1, 1) * 0.22 + torch.randn(n, c, 1, 1) * 0.10
    replacement = torch.where(
        torch.rand(n, 1, 1, 1) < 0.5, clean.roll(1, 0), clean + tone
    )
    changed = clean + alpha * (replacement.clamp(0, 1) - clean)
    target = (alpha > 0.5) & ((changed - clean).abs().amax(1, keepdim=True) > 0.04)
    return changed, target.float()


def negative_loss(logits, mode):
    """Match the number of unmodified locations penalized per healthy crop."""
    flat = logits.flatten(1)
    if mode == "hard":
        picked = flat.topk(4, dim=1).values
    elif mode == "uniform":
        # Hold the main corruption RNG stream fixed across ablations.
        with torch.random.fork_rng(devices=[]):
            indices = torch.randint(flat.shape[1], (len(flat), 4))
        picked = flat.gather(1, indices)
    else:
        raise ValueError("Unknown sampling policy")
    return F.softplus(picked).mean()


class FineContext(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(9, 16, 1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(16, 8, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, 1, 1),
        )

    def forward(self, image, mean, scale):
        deviation = ((image - mean) / scale).clamp(-8, 8)
        return self.layers(torch.cat([image * 2 - 1, deviation, scale * 4], 1))

    @classmethod
    def fit(cls, train, seed, steps=500, *, negatives=None):
        x = torch.tensor(train, dtype=torch.float32) / 255
        n, h, w, _ = x.shape
        side = 24
        if n < 2 or min(h, w) < side:
            raise ValueError("Need at least two healthy grids of size 24 or larger")
        scale, mean = torch.std_mean(x, dim=0, unbiased=False)
        scale = scale.clamp_min(0.025)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = cls()
            opt = torch.optim.AdamW(model.parameters(), lr=0.004)
            for _ in range(steps):

                def offsets(size):
                    return torch.randint(size - side + 1, (12, 1, 1)) + torch.arange(
                        side
                    )

                y, z = offsets(h).transpose(1, 2), offsets(w)
                clean = x[torch.randint(n, (12, 1, 1)), y, z].permute(0, 3, 1, 2)
                changed, truth = corrupt(clean)
                pred = model(
                    changed,
                    mean[y, z].permute(0, 3, 1, 2),
                    scale[y, z].permute(0, 3, 1, 2),
                )
                loss = F.binary_cross_entropy_with_logits(
                    pred, truth, pos_weight=torch.tensor(5.0)
                )
                if negatives is not None:
                    healthy = model(
                        clean,
                        mean[y, z].permute(0, 3, 1, 2),
                        scale[y, z].permute(0, 3, 1, 2),
                    )
                    loss = loss + 0.1 * negative_loss(healthy, negatives)
                opt.zero_grad()
                loss.backward()
                opt.step()
        model.register_buffer("reference", mean.permute(2, 0, 1))
        model.register_buffer("spread", scale.permute(2, 0, 1))
        return model.eval()

    @torch.no_grad()
    def fields(self, data):
        out = []
        for batch in torch.as_tensor(data).split(4):
            x = batch.permute(0, 3, 1, 2).float() / 255
            out.append(
                self(x, self.reference.expand_as(x), self.spread.expand_as(x))[
                    :, 0
                ].numpy()
            )
        return np.concatenate(out)


def selected(field, limit):
    """Grow confident peaks within the predicted positive region."""
    if field.max() <= limit:
        return np.zeros(field.shape, bool)
    _, ids = cv.connectedComponents(np.uint8(field > min(limit, 0.0)))
    keep = np.zeros(ids.max() + 1, bool)
    keep[ids[field > limit]] = True
    return keep[ids]


def render(mask, shape, width=1):
    """Use one binary decision per block of width by width tiles."""
    h, w = mask.shape
    if width > 1:
        padded = np.pad(mask, ((0, -h % width), (0, -w % width)))
        mass = padded.reshape(padded.shape[0] // width, width, -1, width).sum((1, 3))
        area = np.minimum(width, h - np.arange(0, h, width))[:, None] * np.minimum(
            width, w - np.arange(0, w, width)
        )
        mask = mass * 2 >= area
    return mask.repeat(3 * width, 0).repeat(3 * width, 1)[: shape[0], : shape[1]]
