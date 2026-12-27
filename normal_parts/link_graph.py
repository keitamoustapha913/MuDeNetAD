"""Learn a shared weighting of normal cross-location relationships."""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class Graph:
    center: torch.Tensor
    scale: torch.Tensor
    sources: torch.Tensor
    signs: torch.Tensor
    edges: torch.Tensor
    shape: tuple

    @classmethod
    def fit(cls, reference, k=12, gap=0):
        x = torch.as_tensor(reference, dtype=torch.float32)
        h, w, c = x.shape[1:]
        values = x.flatten(1)
        center = values.mean(0)
        scale = values.std(0, unbiased=False).clamp_min(3.0)
        z = (values - center) / scale
        cov = z.T @ z / len(z)
        ids = torch.arange(cov.size(0))
        y = ids // (w * c)
        xloc = ids // c % w
        distance = torch.maximum((y[:, None] - y).abs(), (xloc[:, None] - xloc).abs())
        if gap < 0 or k < 1 or (distance > gap).sum(1).min() < k:
            raise ValueError("Not enough visible cells")
        corr, source = cov.abs().masked_fill(distance <= gap, -1).topk(k)
        signs = cov.gather(1, source).sign()
        redundancy = (
            cov[source[:, :, None], source[:, None, :]]
            * signs[:, :, None]
            * signs[:, None, :]
        )
        variance = cov.diagonal()
        edges = torch.stack(
            [
                corr,
                variance[source],
                variance[:, None].expand_as(corr),
                redundancy.mean(2),
                (redundancy * corr[:, None, :]).mean(2),
                (source % c == ids[:, None] % c).float(),
                distance.gather(1, source).float() / max(h, w),
            ],
            -1,
        )
        return cls(center, scale, source, signs, edges, (h, w, c))

    def normalize(self, images):
        return (torch.as_tensor(images).flatten(1) - self.center) / self.scale

    def predict(self, z, weights):
        matrix = torch.zeros((len(weights), len(weights)), dtype=z.dtype)
        matrix.scatter_(1, self.sources, weights * self.signs)
        return z @ matrix.T


class LinkNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge = nn.Sequential(
            nn.Linear(7, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU()
        )
        self.mix = nn.Sequential(nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, edges):
        x = self.edge(edges)
        local = x.mean(1, keepdim=True).expand_as(x)
        return self.mix(torch.cat([x, local], -1)).squeeze(-1) / x.size(1)


def learn(sets, seed, steps=500):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = LinkNet()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
        for i in range(steps):
            graph, z = sets[i % len(sets)]
            target = torch.randint(z.shape[1], (128,))
            batch = z[torch.randint(len(z), (32,))]
            weights = model(graph.edges[target])
            source = batch[:, graph.sources[target]] * graph.signs[target]
            error = (source * weights).sum(-1) - batch[:, target]
            loss = error.square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


def decorrelate(reference, query):
    """Whiten six measurements within each location using normal data alone."""
    x = torch.as_tensor(reference, dtype=torch.float32)
    center = x.mean(0)
    z = x - center
    cov = torch.einsum("nhwc,nhwd->hwcd", z, z) / len(x)
    eig, vec = torch.linalg.eigh(cov)
    # A three-level noise floor matches the marginal scale in Graph.fit.
    transform = (vec * eig.clamp_min(9).rsqrt().unsqueeze(-2)) @ vec.transpose(-2, -1)

    def apply(value):
        # Restore the units of the graph's minimum scale after whitening.
        return 3 * torch.einsum(
            "nhwc,hwcd->nhwd", torch.as_tensor(value) - center, transform
        )

    return apply(reference), apply(query)


def reliable_fields(spatial, residual, n):
    """Emphasize links that predict held-out normals better than position alone."""
    if n < 2 or n >= len(residual):
        raise ValueError("Need calibration and evaluation examples")
    baseline = spatial.double().square()
    error = residual.double().square()

    def field(values, normal, noise):
        weight = (1 - noise / normal.clamp_min(0.04)).clamp_min(0)
        return (weight * values / noise.clamp_min(0.04)).mean(-1)

    def leave_out(values):
        return (values[:n].sum(0) - values[:n]) / (n - 1)

    held = field(error[:n], leave_out(baseline), leave_out(error))
    grids = field(error[n:], baseline[:n].mean(0), error[:n].mean(0))
    return held.flatten(1).amax(1).tolist(), grids.float().numpy()
