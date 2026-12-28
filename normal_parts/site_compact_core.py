"""Recheck broad inventory warnings using the visible exterior of a learned part."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .site_partial_component import broad_warning, candidates, project


def interior(x, k):
    ref = torch.from_numpy(x[:, :k]).flatten(0, 1).median(0).values.numpy()
    dark = ref <= (ref.min() + ref.max()) / 2
    _, labels = cv.connectedComponents(dark.astype("uint8"))
    center = labels[tuple(n // 2 for n in ref.shape)]
    if not center:
        return None
    region = labels == center
    if region[[0, -1]].any() or region[:, [0, -1]].any():
        return None
    core = cv.erode(region.astype("uint8"), np.ones((5, 5), "uint8")).astype(bool)
    return (region, core) if core.any() else None


def train_net(inputs, targets, seed, classification):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        layers = [nn.Linear(inputs.shape[1], 48), nn.SiLU()]
        if classification:
            layers.append(nn.Linear(48, 1))
        else:
            layers.extend(
                (nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, targets.shape[1]))
            )
        net = nn.Sequential(*layers)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        loss_fn = F.binary_cross_entropy_with_logits if classification else F.l1_loss
        for _ in range(400 if classification else 600):
            ids = torch.randint(len(inputs), (64,))
            loss = loss_fn(net(inputs[ids] - 0.4), targets[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@dataclass
class Interior:
    region: np.ndarray
    core: np.ndarray
    presence: nn.Module
    decoder: nn.Module
    limit: float

    @torch.no_grad()
    def scores(self, x):
        a = torch.from_numpy(x)
        present = self.presence(a[..., ~torch.from_numpy(self.region)] - 0.4).squeeze(
            -1
        )
        error = a[..., torch.from_numpy(self.core)] - self.decoder(
            a[..., ~torch.from_numpy(self.core)] - 0.4
        )
        return present.numpy(), error.mean(-1).numpy()

    @classmethod
    def fit(cls, x, v, k, seed):
        if not 0 < k < x.shape[1]:
            return None
        masks = interior(x, k)
        if masks is None:
            return None
        region, core = masks
        all_parts = torch.from_numpy(x).flatten(0, 1)
        labels = (torch.arange(len(all_parts)) % x.shape[1] < k).float()[:, None]
        presence = train_net(all_parts[:, ~region], labels, seed, True)
        good = torch.from_numpy(x[:, :k]).flatten(0, 1)
        decoder = train_net(good[:, ~core], good[:, core], seed, False)
        model = cls(region, core, presence, decoder, 0.0)
        model.limit = 2 * max(
            0.0,
            float(model.scores(x[:, :k])[1].max()),
            float(model.scores(v[:, :k])[1].max()),
        )
        return model

    @classmethod
    def learn(cls, model, train, validation, seed):
        return cls.fit(
            candidates(model, train)[1],
            candidates(model, validation)[1],
            model.population.count,
            seed,
        )

    def predict(self, model, image, prior, unseen=None):
        k = model.population.count
        side = 3 * (len(model.pattern) // 3)
        if not broad_warning(model, prior):
            return prior
        if unseen is not None:
            stain = unseen.predict(image, np.zeros_like(prior))
            if stain.any():
                return stain
        rows, x = candidates(model, [image])
        present, error = self.scores(x[0, :k])
        keep = (present > 0) & (error > self.limit)
        if not keep.any():
            return prior
        idx = int(np.argmax(np.where(keep, error, -np.inf)))
        return project(prior.shape, rows[0, idx, 1:], side, self.region.astype("f"))
