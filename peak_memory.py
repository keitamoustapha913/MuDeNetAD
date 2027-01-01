"""Measure novelty against the most surprising patches of normal products."""

import torch

from peak_discriminator import tensor


def encode(rows, models):
    x = tensor(rows)
    with torch.no_grad():
        return {
            "raw": x[:, :3].flatten(1),
            **{str(s): net[:-1](x).flatten(1) for s, net in models.items()},
        }


def nearest(queries, memory):
    if queries.keys() != memory.keys() or not memory:
        raise ValueError("Missing representation")
    return {
        method: torch.cdist(x, memory[method]).amin(1).numpy()
        for method, x in queries.items()
    }


def responses(observed, mean, scale, field, y, x, memory, models):
    from peak_discriminator import patches

    batch = patches(observed, mean, scale, y, x)
    distances = nearest(encode(batch, models), memory)
    strength = field[y, x]
    return {"position": strength, **{k: strength * d for k, d in distances.items()}}
