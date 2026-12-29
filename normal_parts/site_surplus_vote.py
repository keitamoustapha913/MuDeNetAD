"""Recheck a disputed surplus before letting it veto a length exchange."""

import torch

from . import extent_dense
from . import site_exchange_extent as exchange
from .site_correspond import normalize
from .site_partial_component import candidates

METHODS = ("frame_choice", "exchange_first", "surplus_vote")


@torch.no_grad()
def votes(detector, patches, cutoff):
    x = normalize(torch.as_tensor(patches).unsqueeze(1))
    scores = torch.stack(
        [detector(torch.rot90(x, k, (-2, -1))).flatten() for k in range(4)]
    )
    return (scores > cutoff).sum(0).numpy()


def review(image, model, twin, net):
    rows, patches = candidates(model, [image])
    pop = model.population
    n = int((rows[0, :, 0] > pop.cutoff).sum())
    if n != pop.count + 1:
        return {}
    record = extent_dense.observe(image, twin.span.dense)
    mask = exchange.review(record, twin, net, image.shape[:2]).get("exchange_extent")
    if mask is None:
        return {}
    options = {"exchange_first": mask}
    support = votes(model.detector, patches[0, :n], pop.cutoff)
    if (support[:-1] > 2).all() and support[-1] == 1:
        options["surplus_vote"] = mask
    return options


def extend(root, previous, prepared, origins):
    import numpy as np

    from localization_metrics import load_mask

    from .data import read

    result = {
        s: {key: list(v[METHODS[0]]) for key in METHODS} for s, v in previous.items()
    }
    if not prepared:
        return result
    paths = sorted(root.glob("test/*/*.png"))
    for s, models in prepared.items():
        for i, (path, row, original) in enumerate(
            zip(paths, result[s][METHODS[0]], origins[s][0], strict=True)
        ):
            if not original[2] or original[2] != row[2]:
                continue
            image = read(path)
            choices = review(image, *models)
            if not choices:
                continue
            target = (
                np.zeros(image.shape[:2], bool)
                if row[0]
                else load_mask(root, path.parent.name, path, image.shape[:2])
            )
            for key, mask in choices.items():
                result[s][key][i] = (
                    *row[:2],
                    mask.sum(),
                    row[3],
                    (mask & target).sum(),
                )
    return result
