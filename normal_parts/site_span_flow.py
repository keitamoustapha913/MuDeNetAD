"""Learn patch likelihoods along the span between discovered supports."""

import cv2 as cv
import numpy as np
import torch

from . import bridge
from . import site_item_density as density
from .data import load_normals, read
from .linked import sample_strip

POLICIES = ("adaptive_extent", "span_global", "span_group")


def extract(image, model):
    boxes = bridge.ends(image, model.cut, model.response)
    if len(boxes) != 2:
        return None
    data = bridge.measure(image, boxes, model.cut, model.response)
    if data is None or data[1] is None:
        return None
    left = boxes[0][0] + boxes[0][2]
    roi = image[:, left : boxes[1][0]]
    radius = round(model.width * 0.4)
    if radius < 1:
        return None
    row = sample_strip(roi, data[0], data[2], radius)
    if row is None:
        return None
    return left, row[0], row[1] * 255


def features(row):
    if row is None:
        return None
    strip = row[2]
    margin = 2 * strip.shape[1]
    a = strip[margin:-margin]
    if not len(a):
        return None
    color = np.median(a, axis=(0, 1))
    return np.concatenate(
        [
            np.broadcast_to(color, a.shape),
            a,
            a - np.median(a, axis=0),
            np.abs(a - cv.blur(a, (1, 5))),
            a - cv.blur(a, (1, 27)),
            np.abs(a - cv.blur(a, (3, 3))),
        ],
        2,
    ).astype("f")


@torch.no_grad()
def response(model, flow, data):
    net, mu, sd = flow
    values = torch.from_numpy(data)
    group = int(model.net(values[0, 0, :3] / 127.5 - 1).argmax())
    score = net((values - mu) / sd).numpy()
    field = cv.blur(np.log1p(score.clip(0)), (3, 5), borderType=cv.BORDER_CONSTANT)
    return group, field


def peak(field):
    # Avoid the background along both edges when choosing a seed.
    margin = field.shape[1] // 3
    inner = field[:, margin : field.shape[1] - margin]
    x, y = np.unravel_index(inner.argmax(), inner.shape)
    return x, y + margin


def project(row, field, shape):
    left, path, strip = row
    point = peak(field)
    _, labels = cv.connectedComponents((field > 0.4 * field[point]).astype("B"))
    along, across = np.where(labels == labels[point])
    width = strip.shape[1]
    indices = along + 2 * width
    out = np.zeros(shape, bool)
    y = np.rint(path[indices]).astype(int) + across - width // 2
    out[y.clip(0, shape[0] - 1), left + indices] = True
    return out


def inspect(root, paths, areas, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    model = bridge.Bridge.learn(train, validation, seed)
    if model is None:
        return

    def describe(images):
        for image in images:
            data = features(extract(model.orient(image), model))
            if data is not None:
                yield data

    samples = list(describe(train))
    if not samples:
        return
    flow = density.fit(np.concatenate([d[::3].reshape(-1, 18) for d in samples]), seed)
    limits = {}
    for data in samples + list(describe(validation)):
        group, field = response(model, flow, data)
        limits[group] = max(limits.get(group, 0), field[peak(field)])
    high = max(limits.values())
    for path, area in zip(paths, areas, strict=True):
        if area:
            yield None, None
            continue
        image = model.orient(read(path))
        row = extract(image, model)
        data = features(row)
        if data is None:
            yield None, None
            continue
        group, field = response(model, flow, data)
        value = field[peak(field)]
        if value <= np.sqrt(high * limits.get(group, high)):
            yield None, None
            continue
        local = project(row, field, image.shape[:2])
        mask = local.T if model.axis else local
        yield mask if value > high else None, mask
