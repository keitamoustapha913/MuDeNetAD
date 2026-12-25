"""Check the number of mobile parts before comparing paired extents."""

from dataclasses import dataclass
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .axis_balance import AxisBalance
from .free_space import FreeSpace
from .mobile_parts import movement_region
from .mobile_scan import fit_density, masses, stable
from .moving_surplus import Surplus
from .paired_extent import lengths


def patches(image, row, radius):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    size = (max(1, round(3.2 * radius)),) * 2
    crops = [
        cv.resize(
            cv.getRectSubPix(gray, size, tuple(np.float32(point[:2]))),
            (24, 24),
            interpolation=cv.INTER_AREA,
        )
        for point in row
    ]
    return torch.from_numpy(np.stack(crops)).float() / 128 - 1


def fit_verifier(data, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(1, 12, 5, 2, padding=2),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, 2, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(576, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    # The final spare proposal is a noisy negative from the same scene.
    target = torch.ones(data.shape[1])
    target[-1] = 0
    for i in range(450):
        x = data[torch.randint(len(data), (32,))].reshape(-1, 1, 24, 24)
        x = x.rot90(i % 4, (-1, -2)) + 0.1 * torch.randn_like(x)
        logits = net(x).view(32, -1)
        loss = F.binary_cross_entropy_with_logits(logits, target.expand_as(logits))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def scores(net, x):
    return (
        torch.stack([net(x.rot90(i, (-1, -2))[:, None]).flatten() for i in range(4)])
        .mean(0)
        .numpy()
    )


def limits(values):
    ordered = np.sort(values, axis=1)
    return float(ordered[:, 1].min()), float(ordered[:, 0].max())


def decision(values, bounds):
    spare, weakest = np.sort(values)[:2]
    if weakest < bounds[0]:
        return -1
    return int(spare > bounds[1])


@dataclass
class AxisInventory:
    verifier: nn.Module
    density: nn.Module
    region: np.ndarray
    space: FreeSpace
    surplus: Surplus
    length: SimpleNamespace
    evidence: dict

    @classmethod
    def learn(cls, train, val, rows, seed):
        with torch.random.fork_rng(devices=[]):
            axis = AxisBalance.learn(train, val, rows, seed)
            if axis is None:
                return None
            radius = axis.pose.radius
            points = rows["train"][:, :-1, :2]
            region = movement_region(train, points, radius, seed)
            if region is None:
                return None
            density = fit_density(train, points, seed, region, radius)
            if density is None:
                return None
            counts = masses(density, val, region)
            index = stable(counts)
            minimum = int(counts[:, index].min())
            space = FreeSpace.learn(
                train, SimpleNamespace(region=region, radius=radius), seed
            )
            if minimum <= 0 or space is None:
                return None
            pairs = list(zip(train, rows["train"], strict=True))
            views = np.stack([axis.pose.observe(im, row)[0] for im, row in pairs])
            modes = abs(
                lengths(axis.endpoint, views)[..., None] - axis.expected
            ).argmin(-1)
            # External score gates replace Surplus's original confidence gate.
            surplus = Surplus.learn(views, modes, np.finfo(float).min)
            if surplus is None:
                return None
            length = SimpleNamespace(
                radius=radius,
                template=axis.pose.template,
                model=SimpleNamespace(
                    net=axis.endpoint, expected=axis.expected, tolerance=axis.tolerance
                ),
            )
            net = fit_verifier(
                torch.stack([patches(im, row, radius) for im, row in pairs]), seed
            )
            held = np.stack(
                [
                    scores(net, patches(im, row, radius))
                    for im, row in zip(val, rows["val"], strict=True)
                ]
            )
            low, high = limits(held)
            evidence = {
                "raw": limits(rows["val"][:, :, 2]),
                "verified": (min(0.0, low), max(0.0, high)),
                "index": index,
                "minimum": minimum,
            }
            return cls(net, density, region, space, surplus, length, evidence)

    def masks(self, image, row):
        fit = self.evidence
        raw = decision(row[:, 2], fit["raw"])
        verified = decision(
            scores(self.verifier, patches(image, row, self.length.radius)),
            fit["verified"],
        )
        result = {}
        if min(raw, verified) < 0:
            missing = self.space.predict(image)
            support = masses(self.density, image[None], self.region)[0, fit["index"]]
            if verified < 0:
                result["unchecked"] = missing
            if support < fit["minimum"]:
                if raw < 0:
                    result["raw"] = missing
                if verified < 0:
                    result["verified"] = missing
                    result["overlap"] = missing
        if max(raw, verified) > 0:
            extra = self.surplus.predict(image, row, self.length)
            if verified > 0 and "allow_overlap" in extra:
                result["overlap"] = extra["allow_overlap"]
            if "ranked" in extra:
                if raw > 0:
                    result["raw"] = extra["ranked"]
                if verified > 0:
                    result["verified"] = result["unchecked"] = extra["ranked"]
        return result
