"""Simulate foreground loss and relocation while preserving background texture."""

import numpy as np
from scipy.ndimage import distance_transform_edt

from .site_scene import edits, features


def foreground(photo):
    center = np.median(photo, axis=(0, 1))
    value = np.log1p(np.linalg.norm(photo - center, axis=2))
    low, high = value.min(), value.max()
    for _ in range(10):
        active = value > (low + high) / 2
        if not active.any() or active.all():
            return np.zeros_like(value, dtype=bool)
        low, high = value[~active].mean(), value[active].mean()
    return active


def relocate(photo, shift):
    active = foreground(photo)
    nearest = distance_transform_edt(
        active, return_distances=False, return_indices=True
    )
    empty = photo[tuple(nearest)]
    moved = np.where(
        np.roll(active, shift, (0, 1))[..., None], np.roll(photo, shift, (0, 1)), empty
    )
    return empty, moved


def prepare(train, query):
    normal = train[-96:]
    local, global_edits = edits(normal)
    rng = np.random.default_rng(42)
    h, w = normal.shape[1:3]
    empty, moved = map(
        np.stack,
        zip(
            *(
                relocate(
                    im,
                    (
                        rng.integers(h // 4, 3 * h // 4),
                        rng.integers(w // 4, 3 * w // 4),
                    ),
                )
                for im in normal
            ),
            strict=True,
        ),
    )
    x = features(
        train[:-96], np.concatenate([local, global_edits, empty, moved, query])
    )
    z = np.arcsinh((x - x[:96].mean(0)) / x[:96].std(0).clip(0.01))
    real = z[:192, None]
    old = np.tile(z[192:288, None], (2, 1, 1))
    new = z[288:480, None]
    return {
        "original": (real, old),
        "parts": (real, new),
        "mixed": (np.concatenate([real, real]), np.concatenate([old, new])),
    }, z[480:]


def ensemble_keys():
    return [
        mode + seed for mode in ("original", "parts", "mixed") for seed in ("42", "7")
    ]


def ensemble(models):
    """Average pre-threshold scores for use with site_scene.inspect."""
    import torch

    class Average(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.members = torch.nn.ModuleList([models[k] for k in ensemble_keys()])

        def forward(self, x):
            return torch.stack([model(x) for model in self.members]).double().mean(0)

    return Average().eval()
