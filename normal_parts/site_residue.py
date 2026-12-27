"""Learn local surface changes from normal color and texture distributions."""

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch import nn

SIDE = 224


def reduce(im):
    return cv.resize(im, (SIDE, SIDE), interpolation=cv.INTER_AREA)


def attributes(im):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    delta = np.abs(gray - cv.blur(gray, (5, 5)))
    texture = cv.blur(delta, (5, 5))
    return np.dstack(
        [cv.blur(im, (3, 3)) // 8, np.minimum(np.sqrt(texture) * 2, 15).astype("uint8")]
    )


def index(im):
    b, g, r, t = cv.split(attributes(im))
    return ((b.astype("i") * 32 + g) * 32 + r) * 16 + t


def offsets():
    y, x = np.indices((SIDE, SIDE), dtype="i")
    return (y // (SIDE // 4) * 4 + x // (SIDE // 4)) * 32**3 * 16


def tables(train):
    hist = np.zeros(16 * 32**3 * 16, "i")
    shift = offsets()
    for im in train:
        np.add.at(hist, shift + index(im), 1)
    hist = hist.reshape(16, 32, 32, 32, 16)

    def lookup(h):
        d = distance_transform_edt(h == 0)
        return np.stack([d, np.log1p(h)], -1).reshape(-1, 2).astype("f")

    return np.concatenate([lookup(h.sum(-1)) for h in hist]), np.concatenate(
        [lookup(h) for h in hist]
    )


def evidence(bank, im):
    keys = offsets() + index(im)
    return np.concatenate([bank[0][keys // 16], bank[1][keys]], -1)


def examples(bank, images, seed=191):
    rng = np.random.default_rng(seed)
    y, x = np.indices((32, 32))
    inputs = []
    targets = []
    for im in images:
        out = im.copy()
        crops = []
        for j in range(4):
            i = (j // 2) * 112 + rng.integers(80)
            k = (j % 2) * 112 + rng.integers(80)
            roi = out[i : i + 32, k : k + 32]
            a, b = rng.uniform(1, 10, 2)
            inside = ((y - 16) / a) ** 2 + ((x - 16) / b) ** 2 <= 1
            if j == 0:
                inside[:] = False
            elif j == 1:
                replacement = (
                    cv.GaussianBlur(roi, (11, 11), 3)
                    if rng.random() < 0.5
                    else np.clip(roi.astype("f") + rng.normal(0, 30, roi.shape), 0, 255)
                )
                roi[inside] = replacement[inside]
            else:
                alpha = rng.uniform(0.25, 1)
                value = rng.uniform(-110, 110) if j == 2 else rng.uniform(-110, 110, 3)
                roi[inside] = np.clip(roi[inside] + alpha * value, 0, 255)
            crops.append((i, k, inside))
        field = evidence(bank, out)
        for i, k, inside in crops:
            inputs.append(field[i : i + 32, k : k + 32].copy())
            targets.append(inside)
    return torch.from_numpy(np.stack(inputs)).permute(0, 3, 1, 2), torch.tensor(
        np.stack(targets), dtype=torch.float32
    )


def fit(sets, seed, control=False):
    from .site_micro import fit as train_net

    if control:
        sets = [(x[:, [0, 1, 0, 1]], y) for x, y in sets]
    return train_net(sets, seed)


@torch.no_grad()
def fields(bank, im, nets):
    x = torch.from_numpy(evidence(bank, im)).permute(2, 0, 1)[None]
    return {
        name: nn.functional.softplus(
            net(x[:, [0, 1, 0, 1]] if name.startswith("raw") else x)
        )[0, 0].numpy()
        for name, net in nets.items()
    }


def score(field):
    return float(cv.blur(field, (5, 5)).max())


def outline(field, shape, ratio=0.3):
    return cv.resize(field, shape[::-1]) > ratio * field.max()


def training_set(images):
    train = [reduce(im) for im in images]
    if len(train) <= 96:
        raise ValueError("Need reference photos and 96 held-out training examples")
    bank = tables(train[:-96])
    return bank, examples(bank, train[-96:])


def proposals(bank, nets, validation, photos):
    """Report only fields stronger than the normal maximum, one photo at a time."""
    limits = dict.fromkeys(nets, 0.0)
    count = 0
    for im in validation:
        count += 1
        for key, field in fields(bank, reduce(im), nets).items():
            limits[key] = max(limits[key], score(field))
    if not count:
        raise ValueError("Need normal validation photos")
    for im in photos:
        current = {}
        for key, field in fields(bank, reduce(im), nets).items():
            peak = score(field)
            if peak > limits[key]:
                current[key] = (round(peak / max(limits[key], 1e-8), 5), field)
        yield current


def choose(size, other, responses, cutoff=1.5, factor=4):
    """Use only the incoming areas and scores relative to normal maxima."""
    strength = min(responses.get(k, [0])[0] for k in ("raw42", "raw7"))
    if size == 0 and strength > cutoff:
        return "spot"
    if min(size, other) > 0 and max(size, other) > factor * min(size, other):
        if strength > 0:
            return "spot"
        if size > other:
            return "other"
    return "same"


def inspect(bank, nets, validation, photos, prior, alternate, seed):
    if set(nets) != {"raw42", "raw7"} or str(seed) not in ("42", "7"):
        raise ValueError("Expected both color-only networks and a matching seed")
    scored = proposals(bank, nets, validation, photos)
    for r, old, other in zip(scored, prior, alternate, strict=True):
        if old.shape != other.shape:
            raise ValueError("Different mask shapes")
        action = choose(old.sum(), other.sum(), r)
        if action == "spot":
            yield outline(r["raw" + str(seed)][1], old.shape, 0.15)
        else:
            yield other if action == "other" else old
