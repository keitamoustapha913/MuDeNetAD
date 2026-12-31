"""Learn surface identities from the likelihood of an observed inventory."""

import copy

import numpy as np
import torch
from torch import nn

from normal_parts.site_orbit import assignments, describe_objects


def describe(bank, count, radius=100):
    if len(bank) % count or count < 2:
        raise ValueError("Expected complete groups of repeated objects")
    return np.stack(
        [describe_objects(tile, [(112, 112)], radius)[0] for tile in bank]
    ).reshape(-1, count, 60)


def log_count(logits, number):
    """Sum over every latent assignment with the requested binary class count."""
    if logits.ndim != 2 or not 0 <= number <= logits.shape[1]:
        raise ValueError("Invalid group shape or count")
    yes = nn.functional.logsigmoid(logits)
    no = nn.functional.logsigmoid(-logits)
    masses = [torch.zeros_like(logits[:, 0])]
    for i in range(logits.shape[1]):
        nxt = [masses[0] + no[:, i]]
        for k in range(1, len(masses)):
            nxt.append(torch.logaddexp(masses[k] + no[:, i], masses[k - 1] + yes[:, i]))
        nxt.append(masses[-1] + yes[:, i])
        masses = nxt
    return masses[number]


def fit_types(x, seed, extra=None, *, inventory=True):
    best = assignments(x)
    if best is None or len(best[2]) != 2:
        return None
    support, labels, counts = best
    index = int(counts.argmin())
    number = int(counts[index])
    target = torch.tensor(labels == index, dtype=torch.float32)
    if extra is not None:
        x = np.concatenate([x, extra], axis=-1)
    mean = x.mean((0, 1))
    std = x.std((0, 1)).clip(1e-4)

    def normalized(z):
        return torch.as_tensor((z - mean) / std, dtype=torch.float32)

    data = normalized(x)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        network = nn.Sequential(
            nn.Linear(data.shape[-1], 32), nn.SiLU(), nn.Linear(32, 1)
        )
        optimizer = torch.optim.AdamW(network.parameters(), lr=0.01)
        for i in range(250):
            logits = network(data).squeeze(-1)
            if i < 25 or not inventory:
                loss = nn.functional.binary_cross_entropy_with_logits(logits, target)
            else:
                loss = -log_count(logits, number).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if i == 24:
                initial = copy.deepcopy(network)

    @torch.no_grad()
    def classify(z, initial_only=False):
        net = initial if initial_only else network
        return net(normalized(z)).squeeze(-1).numpy()

    return support, number, classify


def surface_features(bank):
    """Describe texture and local color changes within the central surface."""
    from normal_parts.site_item_depth import describe as patch

    y, x = np.indices((48, 48))
    valid = np.hypot(y - 24, x - 24) <= 18
    return np.stack([patch(im)[valid] for im in bank]), np.column_stack(
        np.where(valid)
    ) * 2


def novelty(train, query, labels, types):
    """Score the same pixels against separate inventories or a pooled control."""
    out = np.empty(query.shape[:2], "f")
    for label in np.unique(types):
        x = train[labels == label].reshape(-1, train.shape[-1])
        if len(x) < 2:
            raise ValueError("Unrepresented class")
        mu = x.mean(0)
        precision = np.linalg.pinv(np.cov(x.T), hermitian=True, rcond=1e-6).astype("f")
        d = query[types == label] - mu
        out[types == label] = np.sum((d @ precision) * d, axis=-1)
    return out


def peaks(scores, coords, frames):
    n, k = frames.shape[:2]
    strength = scores.reshape(n, k, -1)
    which = np.argmax(strength.reshape(n, -1), axis=1)
    obj, loc = np.divmod(which, len(coords))
    transforms = frames[np.arange(n), obj].copy()
    transforms[:, :, :2] *= 2 / 3
    points = np.column_stack([coords[loc, ::-1], np.ones(n)])
    xy = np.einsum("ijk,ik->ij", transforms, points)
    return strength.max((1, 2)), xy
