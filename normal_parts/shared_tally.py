"""Transfer composition estimates using whole examples of intact products."""

from dataclasses import dataclass

import torch
from torch import nn

from . import shared_atlas as at


def pool(z, n):
    s = 32 // n
    return z.reshape(len(z), n, s, n, s, -1).mean((2, 4)).flatten(1, 2)


def neighbors(ref, q, scales=(1, 2, 4, 8), k=3):
    d = []
    for n in scales:
        r = pool(ref, n).sqrt().flatten(1)
        t = pool(q, n).sqrt().flatten(1)
        d.append(torch.cdist(t, r) / n)
    dist = torch.stack(d).mean(0)
    val, idx = dist.topk(k, largest=False)
    return val.mean(1), idx


def normprofile(ref, idx):
    return torch.cat([ref[ii].mean(1) for ii in idx.split(16)])


def measurements(ref, q, idx):
    r = normprofile(ref, idx)
    maps = []
    for n in (32, 8, 4, 2, 1):
        a, b = pool(q, n), pool(r, n)
        diff = (a.sqrt() - b.sqrt()).square()
        maps.append(
            diff.sum(2)
            .reshape(-1, n, n)
            .repeat_interleave(32 // n, 1)
            .repeat_interleave(32 // n, 2)
        )
        d = (
            ((a - b) / (a + b + 0.01))
            .reshape(len(a), n, n, -1)
            .repeat_interleave(32 // n, 1)
            .repeat_interleave(32 // n, 2)
            .flatten(1, 2)
        )
        maps.extend(
            [(d * q).sum(2).reshape(-1, 32, 32), (-d * r).sum(2).reshape(-1, 32, 32)]
        )
    p = ref.mean(0)
    maps.extend(
        [
            at.divergence(q, p).reshape(-1, 32, 32).clamp_max(10) / 5,
            (q.sqrt() - p.sqrt()).square().sum(2).reshape(-1, 32, 32),
        ]
    )
    return torch.stack(maps, 1)


def examples(z):
    ref = z[:48]
    q = z[48:]
    i = torch.arange(32)
    y, x = i[:, None], i[None]
    xy = torch.randint(32, (2, len(q), 1, 1))
    h, w = torch.randint(2, 17, (2, len(q), 1, 1))
    mask = ((x - xy[0]).abs() < w / 2) & ((y - xy[1]).abs() < h / 2)
    mask[::5] = False
    other = q.roll(1, 0).roll(int(torch.randint(1, 1024, ())), 1)
    mixed = torch.where(mask.flatten(1)[..., None], other, q)
    _, idx = neighbors(ref, mixed)
    return measurements(ref, mixed, idx), mask.float()


@torch.random.fork_rng(devices=[])
def regressor(codes, seed, local=False):
    torch.manual_seed(seed)
    x, y = [
        torch.cat(items)
        for items in zip(*(examples(z) for z in codes for _ in range(3)))
    ]
    if local:
        x = local_only(x)
    net = nn.Sequential(
        nn.Conv2d(x.shape[1], 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(300):
        idx = torch.randint(len(y), (12,))
        pred = net(x[idx])[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(pred, y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def local_only(x):
    out = x.clone()
    out[:, 3:15] = 0
    return out


@torch.no_grad()
def infer(net, ref, q, local=False):
    predictions = []
    distances = []
    for block in q.split(24):
        dist, idx = neighbors(ref, block)
        x = measurements(ref, block, idx)
        if local:
            x = local_only(x)
        predictions.append(net(x)[:, 0].flatten(1).sigmoid())
        distances.append(dist)
    return torch.cat(predictions), torch.cat(distances)


def mass(z):
    return (z - 0.1).relu().sum(1)


@dataclass
class Composition:
    encoder: nn.Module
    segmenter: nn.Module
    ref: torch.Tensor
    limit: float
    mass_limit: float
    local: bool

    @classmethod
    def learn(cls, sources, bank, valid, seed, local=False):
        encoder = at.train(sources, seed)
        return cls.fit(encoder, sources, bank, valid, seed, local)

    @classmethod
    def fit(cls, encoder, sources, bank, valid, seed, local=False):
        net = regressor([at.profiles(encoder, x) for x in sources], seed, local)
        ref = at.profiles(encoder, bank)
        z, d = infer(net, ref, at.profiles(encoder, valid), local)
        return cls(encoder, net, ref, float(d.max()), float(mass(z).max()), local)

    def fields(self, x):
        return infer(self.segmenter, self.ref, at.profiles(self.encoder, x), self.local)

    def masks(self, z, d, mode="neighbors"):
        if mode == "neighbors":
            alert = d > self.limit
        elif mode == "mass":
            alert = mass(z) > self.mass_limit
        else:
            raise ValueError(mode)
        return (z > 0.1) & alert[:, None]

    def predict(self, image):
        query = torch.from_numpy(at.patches(image))[None]
        mask = self.masks(*self.fields(query))[0].numpy()
        return mask[at.index_map(image.shape[:2])]
