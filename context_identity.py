"""Learn an identity check from recurring components and enlarged distractors."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from normal_parts.mobile_parts import gray_grid


def patch(view, point, width):
    coords = np.linspace(-width / 2, width / 2, 17, dtype="f")
    u, v = np.meshgrid(coords, coords)
    return cv.remap(
        view,
        u + float(point[0]),
        v + float(point[1]),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REFLECT,
    )


def candidate(image, mask, width):
    view = gray_grid(image)
    y, x = np.where(mask)
    center = (
        (x.mean() + 0.5) * view.shape[1] / image.shape[1] - 0.5,
        (y.mean() + 0.5) * view.shape[0] / image.shape[0] - 0.5,
    )
    return patch(view, center, width)


def samples(model, images, span=3):
    good = []
    bad = []
    width = span * model.search.outer
    for im in images:
        view = gray_grid(im)
        for x, y, _ in model.search.locate(im)[:-1]:
            good.append(
                patch(
                    view,
                    (
                        x * view.shape[1] / im.shape[1] - 0.5,
                        y * view.shape[0] / im.shape[0] - 0.5,
                    ),
                    width,
                )
            )
        _, mask, _ = model.locate(im)
        if mask.any():
            bad.append(candidate(im, mask, width * 1.5))
    return np.stack(good), np.stack(bad)


def normalize(x):
    t = torch.from_numpy(x)[:, None]
    return (t - t.mean((2, 3), keepdim=True)) / t.std((2, 3), keepdim=True).clamp_min(4)


@torch.random.fork_rng(devices=[])
def train(data, seed):
    torch.manual_seed(seed)
    good, bad = map(normalize, data)
    net = nn.Sequential(
        nn.Conv2d(1, 8, 3),
        nn.SiLU(),
        nn.AvgPool2d(2),
        nn.Conv2d(8, 12, 3),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(300, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    y = torch.arange(64) < 32
    for _ in range(250):
        x = torch.cat([v[torch.randint(len(v), (32,))] for v in (good, bad)])
        x = torch.rot90(x, int(torch.randint(4, ())), (2, 3))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x).flatten(), y.float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def confidence(net, tile):
    x = normalize(tile[None])
    return float(net(torch.cat([torch.rot90(x, i, (2, 3)) for i in range(4)])).mean())


class IdentityReview:
    """Check the location and learned appearance before adding a new warning."""

    def __init__(self, region, nets, span):
        self.region = region
        self.nets = nets
        self.width = region.model.search.outer * 1.5 * span

    @classmethod
    def learn(cls, images, valid, seeds, span):
        from context_reach import Reach

        region = Reach.learn(images)
        if region is None:
            return None
        region.calibrate(valid)
        data = samples(region.model, images, span)
        return cls(region, [train(data, seed) for seed in seeds], span)

    def refine(self, image, prior):
        if prior.any():
            return prior
        mask = self.region.refine(image, prior)
        if not mask.any():
            return prior
        tile = candidate(image, mask, self.width)
        value = max(confidence(net, tile) for net in self.nets)
        return mask if value > 0 else prior
