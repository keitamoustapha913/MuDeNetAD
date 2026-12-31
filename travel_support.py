"""Estimate where mobile objects can travel from their locations in healthy products."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from normal_parts import mobile_counts as mobile
from normal_parts import mobile_spectrum as spectrum
from normal_parts.live_mobile import gray
from vacant_area import examples, interior


def ranks(mask):
    """Measure relative progress through foreground on each scan line."""
    m = mask.astype("f")
    return np.stack(
        [
            (m.cumsum(axis) - m * 0.5) / m.sum(axis, keepdims=True).clip(1)
            for axis in (0, 1)
        ],
        -1,
    )


def samples(rows, seed, per_image=1024):
    rng = np.random.default_rng(seed)
    positive = []
    reference = []
    for image, occupied in rows:
        mask = interior(image)
        pos = mask & occupied.astype(bool)
        if not pos.any() or mask.all():
            continue
        xy = ranks(mask)
        for points, field in [(positive, pos), (reference, mask)]:
            candidates = xy[field]
            points.append(candidates[rng.integers(len(candidates), size=per_image)])
    if len(positive) < 12:
        raise ValueError("Insufficient independent views")
    return np.stack(positive), np.stack(reference)


def discover(images):
    small = np.stack([mobile.gray_image(im) for im in images])
    spec = mobile.discover(small[:64])
    if len(spec) < 6:
        return None
    discovery = spectrum.discover(small, spec)
    if discovery is None:
        return None
    rows = list(examples(small, spec, discovery))
    return rows if len(rows) >= 12 else None


@torch.random.fork_rng(devices=[])
def density(pos, ref, seed, steps=800):
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
    )
    optim = torch.optim.AdamW(model.parameters(), lr=0.005)
    x = torch.from_numpy(np.stack([ref, pos])).reshape(2, -1, 2)
    for _ in range(steps):
        ids = torch.randint(x.shape[1], (512,))
        logits = model((x[:, ids] - 0.5) * 4).squeeze(-1)
        loss = (
            nn.functional.softplus(logits[0]).mean()
            + nn.functional.softplus(-logits[1]).mean()
        )
        optim.zero_grad()
        loss.backward()
        optim.step()
    return model.eval()


@torch.no_grad()
def score(model, x):
    return model((torch.as_tensor(x) - 0.5) * 4).squeeze(-1).numpy()


@dataclass
class Support:
    model: nn.Module
    levels: dict

    @classmethod
    def learn(cls, rows, seed):
        pos, ref = samples(rows, 42)
        hold = np.arange(len(pos)) % 4 == 0
        model = density(pos[~hold], ref[~hold], seed)
        calibration = score(model, pos[hold]).ravel()
        levels = {
            str(q): float(np.quantile(calibration, q)) for q in (0, 0.001, 0.01, 0.05)
        }
        return cls(model, levels)

    def maps(self, image):
        raw = gray(image)
        mask = interior(raw)
        coords = ranks(mask)
        field = np.full(mask.shape, -np.inf, dtype="f")
        field[mask] = score(self.model, coords[mask])
        return {key: field >= limit for key, limit in self.levels.items()}
