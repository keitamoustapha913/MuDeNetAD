"""Combine independent orientation and tip evidence over a full rotation."""

import numpy as np
import torch

from . import extent_dense, site_endpoint_search, site_profile_direction


@torch.no_grad()
def scores(image, anchors, scale, logits, net):
    angles = np.broadcast_to(np.arange(logits.shape[1]) * 3, logits.shape)
    strips, grid = extent_dense.sample(image, anchors, scale, angles, compact=False)
    response = net(site_endpoint_search.encode(strips)).reshape(*logits.shape, -1)
    return response.numpy(), grid


def choose(response, grid, logits, weight=1.0):
    combined = response + weight * logits[:, :, None]
    best = combined.reshape(len(response), -1).argmax(1)
    rotation, ends = np.unravel_index(best, combined.shape[1:])
    return ends, grid[np.arange(len(response)), rotation]


@torch.no_grad()
def measure(image, record, scale, direction, net):
    anchors = record[2][:2, 24, 5]
    logits = direction(site_profile_direction.views(image, anchors, scale)).squeeze(-1)
    response, grid = scores(image, anchors, scale, logits.numpy(), net)
    return choose(response, grid, logits.numpy())


def calibrated(validation, typical):
    """Only remeasure pairs with two plausible detected anchors."""
    minimum = min(record[0][1] for record in validation)
    limit = max(abs(typical - rec[1][:2, None]).min(1).max() for rec in validation)

    def review(image, record, detector, direction, net, expected):
        if record[0][1] < minimum:
            return None
        return site_endpoint_search.review(
            image, record, detector, direction, net, expected, measure_fn=measure, limit=limit
        )

    return review
