"""Learn to refine tile scores by exchanging information across predicted edges."""

import torch
from torch import nn
from torch.nn import functional as F

from fine_context import corrupt, negative_loss


def messages(state, edges):
    """Gather right, left, lower and upper scores with the matching edge evidence."""
    values = []
    for channel, axis in enumerate((-1, -2)):
        link = edges[:, channel : channel + 1]
        for offset in (-1, 1):
            neighbor = state.roll(offset, axis)
            barrier = link if offset == -1 else link.roll(1, axis)
            pair = torch.cat((neighbor, barrier), 1)
            pair.select(axis, -1 if offset == -1 else 0).zero_()
            values.append(pair)
    return torch.cat(values, 1)


class Refine(nn.Module):
    def __init__(self, use_edges):
        super().__init__()
        self.use_edges = use_edges
        self.step = nn.Sequential(nn.Conv2d(10, 12, 1), nn.SiLU(), nn.Conv2d(12, 1, 1))

    def forward(self, raw, edges):
        barriers = edges.sigmoid() if self.use_edges else torch.zeros_like(edges)
        state = raw
        for _ in range(3):
            context = messages(state, barriers)
            state = raw + self.step(torch.cat((raw, state, context), 1))
        return state

    @classmethod
    def fit_pair(cls, base, data, seed, steps=300):
        x = torch.tensor(data, dtype=torch.float32) / 255
        n, h, w, _ = x.shape
        mean = base.reference.permute(1, 2, 0)
        scale = base.spread.permute(1, 2, 0)
        side = 24

        def positions(size):
            return torch.randint(size - side + 1, (12, 1, 1)) + torch.arange(side)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            nets = {"neighbors": cls(False), "edges": cls(True)}
            nets["edges"].load_state_dict(nets["neighbors"].state_dict())
            opts = {
                k: torch.optim.AdamW(net.parameters(), lr=0.004)
                for k, net in nets.items()
            }
            for _ in range(steps):
                y, z = positions(h).transpose(1, 2), positions(w)
                clean = x[torch.randint(n, (12, 1, 1)), y, z].permute(0, 3, 1, 2)
                changed, truth = corrupt(clean)
                a, b = mean[y, z].permute(0, 3, 1, 2), scale[y, z].permute(0, 3, 1, 2)
                with torch.no_grad():
                    raw, edges = base(
                        torch.cat([changed, clean]),
                        a.repeat(2, 1, 1, 1),
                        b.repeat(2, 1, 1, 1),
                    )
                for key, net in nets.items():
                    edited, healthy = net(raw, edges).chunk(2)
                    loss = F.binary_cross_entropy_with_logits(
                        edited, truth, pos_weight=torch.tensor(5.0)
                    )
                    loss = loss + 0.1 * negative_loss(healthy, "hard")
                    opts[key].zero_grad()
                    loss.backward()
                    opts[key].step()
        return {key: net.eval() for key, net in nets.items()}


@torch.no_grad()
def maps(base, nets, images):
    for batch in torch.as_tensor(images).split(4):
        x = batch.permute(0, 3, 1, 2).float() / 255
        raw, links = base(x, base.reference.expand_as(x), base.spread.expand_as(x))
        fields = {"raw": raw[:, 0].numpy()}
        for name, net in nets.items():
            fields[name] = net(raw, links)[:, 0].numpy()
        for i in range(len(batch)):
            yield {name: f[i] for name, f in fields.items()}
