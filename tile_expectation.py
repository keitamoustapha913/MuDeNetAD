"""Predict a distribution of normal tile colors from disjoint context."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def colors(tiles):
    b, g, r = (torch.as_tensor(tiles).float() / 255).unbind(-1)
    return torch.stack(((b + g + r) / 3, b - g, r - g), -1)


def neighbors(x, b, y, z):
    # Reverse an offset when it leaves the grid. No neighboring index may equal the
    # queried location, including at the frame edge.
    _, h, w, _ = x.shape
    if min(h, w) <= 12:
        raise ValueError("Grids must be wider and taller than 12 cells")
    out = []
    for d in (2, 6):
        for offset in (-d, d):
            dy = y + offset
            dz = z + offset
            yy = torch.where((dy < 0) | (dy >= h), y - offset, dy)
            zz = torch.where((dz < 0) | (dz >= w), z - offset, dz)
            out.extend((x[b, yy, z], x[b, y, zz]))
    return torch.stack(out, -2)


class Expectation(nn.Module):
    def __init__(self, mean, scale, modes=4):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        self.net = nn.Sequential(
            nn.Linear(30, 48),
            nn.SiLU(),
            nn.Linear(48, 48),
            nn.SiLU(),
            nn.Linear(48, modes * 7),
        )

    def forward(self, near, mean, scale):
        ref = near[:, :4].mean(1)
        features = torch.cat(
            [(mean - ref) * 4, scale * 4, (near - ref[:, None]).flatten(1) * 4], 1
        )
        out = self.net(features).view(len(near), -1, 7)
        log_weight = out[:, :, 0].log_softmax(1)
        centers = ref[:, None] + out[:, :, 1:4] * 0.1
        widths = F.softplus(out[:, :, 4:]) * 0.05 + 0.006
        return log_weight, centers, widths

    @staticmethod
    def distances(target, centers, widths):
        return ((target[:, None] - centers).abs() / widths).sum(-1)

    @classmethod
    def fit(cls, train, seed, steps=1000):
        x = colors(train)
        n, h, w, _ = x.shape
        scale, mean = torch.std_mean(x, dim=0, unbiased=False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls(mean, scale.clamp_min(0.006))
            opt = torch.optim.AdamW(net.parameters(), lr=0.003)
            for _ in range(steps):
                b, y, z = [torch.randint(k, (1024,)) for k in (n, h, w)]
                near = neighbors(x, b, y, z)
                logw, mu, s = net(near, mean[y, z], net.scale[y, z])
                distance = net.distances(x[b, y, z], mu, s)
                loss = -torch.logsumexp(
                    logw - distance - (2 * s).log().sum(-1), 1
                ).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return net.eval()

    @torch.no_grad()
    def maps(self, data, *, ablation=False):
        x = colors(data)
        n, h, w, _ = x.shape
        if self.mean.shape != (h, w, 3):
            raise ValueError("Input and fitted grid differ")
        for i in range(n):
            y, z = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
            near = neighbors(x, i, y.flatten(), z.flatten())
            mean = self.mean.view(-1, 3)
            scale = self.scale.view(-1, 3)
            target = x[i].view(-1, 3)
            logw, mu, s = self(near, mean, scale)
            d = self.distances(target, mu, s)
            expected = (logw.exp()[:, :, None] * mu).sum(1)
            estimates = {
                "location": mean,
                "surround": near[:, :4].mean(1),
                "mixture": expected,
            }
            errors = {
                k: float((v - target).square().mean()) for k, v in estimates.items()
            }
            fields = {
                "location": ((target - mean).abs() / scale).sum(1),
                "surround": (target - estimates["surround"]).abs().sum(1),
                "mixture": -torch.logsumexp(logw - d, 1),
            }
            if ablation:
                fields = {
                    "residual": (target - expected).abs().sum(1),
                    "scaled": ((target - expected).abs() / scale).sum(1),
                    "likelihood": -torch.logsumexp(logw - d - (2 * s).log().sum(-1), 1),
                    "mixture": fields["mixture"],
                }
            yield (
                {
                    k: cv.GaussianBlur(v.view(h, w).numpy(), (3, 3), 0.8)
                    for k, v in fields.items()
                },
                errors,
            )


def select(field, peak, grow):
    if field.max() <= peak:
        return np.zeros(field.shape, bool)
    n, ids = cv.connectedComponents(np.uint8(field > grow))
    active = np.zeros(n, bool)
    active[ids[field > peak]] = True
    return active[ids]
