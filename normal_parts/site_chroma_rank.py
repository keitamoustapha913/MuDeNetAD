"""Learn a spatial warning score by ranking displaced normal patches against originals."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_chroma_field import ChromaField, fields, neural_field, segment


class RankNet(nn.Module):
    """Learn positive averaging weights across scales and neighboring offsets."""

    def __init__(self):
        super().__init__()
        self.scales = nn.Parameter(torch.zeros(3))
        self.neighbors = nn.Parameter(torch.zeros(7, 7))

    def forward(self, x):
        fused = (x * self.scales.softmax(0)).sum(-1).amax(1, keepdim=True)
        kernel = self.neighbors.flatten().softmax(0).reshape(1, 1, 7, 7)
        return nn.functional.conv2d(fused, kernel, padding=3)


def inputs(image, mean, scale):
    z = abs((fields(image) - mean) / scale)
    return z.reshape(*mean.shape[:2], 3, 3).transpose(3, 0, 1, 2)


def copies(model, train, seed, *, small=False):
    rng = np.random.default_rng(seed)
    sites = np.argwhere(model.core)
    pairs = []
    for _ in range(512):
        y, x = 4 * sites[rng.integers(len(sites))] + 2
        y = int(np.clip(y, 50, train[0].shape[0] - 46))
        x = int(np.clip(x, 50, train[0].shape[1] - 46))
        area = np.s_[y - 50 : y + 46, x - 50 : x + 46]
        grid = np.s_[(y - 50) // 4 : (y + 46) // 4, (x - 50) // 4 : (x + 46) // 4]
        j = int(rng.integers(len(train)))
        donor = train[(j + int(rng.integers(1, len(train)))) % len(train)]
        radius = int(rng.integers(4, 11) if small else rng.integers(12, 33))
        v, u = rng.integers([radius, radius], np.array(donor.shape[:2]) - radius + 1)
        original = train[j][area].copy()
        moved = original.copy()
        dst = np.s_[50 - radius : 50 + radius, 50 - radius : 50 + radius]
        original[dst] = donor[area][dst]
        moved[dst] = donor[v - radius : v + radius, u - radius : u + radius]
        pairs.append(
            [
                inputs(im, model.mean[grid], model.scale[grid])[:, 9:16, 9:16]
                for im in (original, moved)
            ]
        )
    return torch.from_numpy(np.array(pairs))


@torch.random.fork_rng(devices=[])
def fit(model, train, seed, *, small=False):
    torch.manual_seed(seed)
    data = copies(model, train, seed, small=small)
    net = RankNet()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.025)
    for _ in range(200):
        batch = data[torch.randint(len(data), (64,))]
        before, after = net(batch.flatten(0, 1))[:, :, 3, 3].view(-1, 2).unbind(1)
        loss = nn.functional.softplus(1 + before - after).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval()


@dataclass
class RankReview:
    model: ChromaField
    net: RankNet
    limit: float

    @classmethod
    def learn(
        cls, model, train, validation, seed, *, wide=False, small=False, contrast=None
    ):
        if sum((wide, small, contrast is not None)) > 1:
            raise ValueError(
                "Choose one fixed filter, small-copy training or contrast training"
            )
        if contrast is not None:
            from .site_chroma_contrast import fit_contrast

            net = fit_contrast(model, train, seed, hard=contrast)
        elif wide:
            net = RankNet().eval()
            with torch.no_grad():
                net.scales[:2].fill_(-torch.inf)
        else:
            net = fit(model, train, seed, small=small)
        review = cls(model, net, 0.0)
        review.limit = max(
            float(review.score(im)[model.core].max())
            for split in (train, validation)
            for im in split
        )
        return review

    @property
    def core(self):
        return self.model.core

    @torch.no_grad()
    def score(self, image):
        x = inputs(image, self.model.mean, self.model.scale)
        return self.net(torch.from_numpy(x)[None])[0, 0].numpy()

    def predict(self, image, prior):
        if prior.any():
            return prior
        response = self.score(image)
        if response[self.core].max() <= self.limit:
            return prior
        x = inputs(image, self.model.mean, self.model.scale).max(0)
        learned = neural_field(x, self.model.net)
        mask = segment(response, self.core, self.limit, learned)
        return (
            cv.resize(
                mask.astype("B"), prior.shape[::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
        )
