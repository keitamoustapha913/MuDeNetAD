"""Learn complementary visual roles from co-occurring crops, without type labels."""

import numpy as np
import torch
from torch import nn

from moving_modes import crops, outline
from moving_remainder import discover, ranks
from normal_parts.motif_space import MotifSpace
from normal_parts.patch_search import PatchSearch


def prepare_pairs(images):
    search = PatchSearch.learn(images)
    if search is None:
        return None
    space = MotifSpace(search, images)
    samples = [space.extract(im) for im in images]
    if discover(ranks(samples)) != 2:
        return None
    pairs = [
        (im, row[:2])
        for im, (_, row) in zip(images, samples, strict=True)
        if len(row) >= 2
    ]
    shapes = np.array([[p[1:3] for p in row] for _, row in pairs])
    span = float(np.quantile(shapes[:, :, 0], 0.75))
    x = np.stack([crops(im, row, span) for im, row in pairs])
    return space, span, x, shapes


def complementary(z):
    # Either assignment of the two roles is valid.
    a, b = z.unbind(1)
    return (nn.functional.softplus(z).sum(1) - torch.logaddexp(a, b)).mean()


@torch.random.fork_rng(devices=[])
def fit_roles(x, seed, shuffle=False, steps=300):
    torch.manual_seed(seed)
    data = torch.from_numpy(x)
    if shuffle:
        flat = data.flatten(0, 1)
        data = flat[
            torch.randperm(len(flat), generator=torch.Generator().manual_seed(seed))
        ].reshape_as(data)
    net = nn.Sequential(
        nn.Conv2d(1, 8, 5, 2, 2),
        nn.SiLU(),
        nn.Conv2d(8, 12, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, 2, 1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(16 * 3 * 8, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(steps):
        batch = data[torch.randint(len(data), (24,))].flatten(0, 1)[:, None]
        if torch.rand(()) < 0.5:
            batch = batch.flip(-2)
        loss = complementary(net(batch).reshape(-1, 2))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def logits(net, x):
    t = torch.from_numpy(x.reshape(-1, 1, 24, 64))
    return ((net(t) + net(t.flip(-2))) / 2).numpy().reshape(-1, 2)


def conflict(z):
    return np.where((z[:, 0] > 0) == (z[:, 1] > 0), abs(z).min(1), 0)


class PairReview:
    def __init__(self, data, seed, shuffle=False):
        self.space, self.span, x, shapes = data
        self.net = fit_roles(x, seed, shuffle)
        z = logits(self.net, x)
        self.separated = int((np.signbit(z[:, 0]) != np.signbit(z[:, 1])).sum())
        self.sizes = None
        if self.separated > len(x) / 2:
            self.sizes = np.array([np.median(shapes[(z > 0) == k], 0) for k in (0, 1)])
        self.limit = 0.0

    def measure(self, image):
        parts = self.space.extract(image)[1][:2]
        if len(parts) < 2 or self.sizes is None:
            return 0.0, np.zeros(image.shape[:2], bool)
        z = logits(self.net, crops(image, parts, self.span))
        value = float(conflict(z)[0])
        ids = (z[0] > 0).astype(int) + 1
        mask = outline(image.shape[:2], parts, ids, np.ones(2, int), *self.sizes.T)
        return value, mask

    def calibrate(self, images):
        self.limit = max(self.measure(im)[0] for im in images)

    def refine(self, image, prior):
        if prior.any():
            return prior
        value, mask = self.measure(image)
        return mask if value > self.limit else prior
