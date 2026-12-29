"""Learn persistent ranges of hue inside regions discovered from healthy images."""

import cv2 as cv
import numpy as np

from . import site_material_codes as codes

METHODS = ("shared_transition", "fixed_presence", "material_presence")


def hue(image):
    return cv.cvtColor(cv.blur(image, (7, 7)), cv.COLOR_BGR2HSV)[::4, ::4, 0]


def tails(values, center):
    # Put the cut in the hue circle opposite the region's average hue.
    rotated = (values.astype(int) - center + 90) % 180
    counts = np.bincount(rotated, minlength=180).cumsum()
    return np.r_[counts, len(values) - counts] / len(values)


def reference(train, val, region):
    sample = train[:, region]
    center = round(np.angle(np.exp(1j * sample * np.pi / 90).mean()) * 90 / np.pi)
    floor = np.min(
        [tails(row, center) for row in np.concatenate((sample, val[:, region]))], 0
    )
    return center, floor


def missing(values, center, floor):
    observed = tails(values, center)
    return bool(((floor >= 0.02) & (observed < 0.5 * floor)).any())


def learn(train, train_hue, val_hue, seed):
    data = np.stack([codes.patches(im) for im in train[::6]])
    net = codes.fit(data, seed)
    parts = codes.interiors(codes.encode(net, data).mean(0))
    regions = []
    for mask, code in parts:
        region = (
            cv.resize(
                mask.astype("B"), train_hue.shape[:0:-1], interpolation=cv.INTER_NEAREST
            )
            > 0
        )
        center, floor = reference(train_hue, val_hue, region)
        regions.append((mask, code, region, center, floor))
    return net, regions


def predict(image, net, regions):
    h = hue(image)
    absent = [
        (mask, code)
        for mask, code, region, center, floor in regions
        if missing(h[region], center, floor)
    ]
    if not absent:
        return {}
    prob = codes.encode(net, codes.patches(image)[None])[0]
    shape = image.shape[1::-1]
    fixed = np.zeros(image.shape[:2], bool)
    adaptive = fixed.copy()
    for mask, code in absent:
        fixed |= cv.resize(mask.astype("B"), shape, interpolation=cv.INTER_NEAREST) > 0
        # The wider texture patch extends about three feature cells from its center.
        support = cv.dilate(mask.astype("B"), np.ones((7, 7), "B"))
        adaptive |= cv.resize(support * prob[:, :, code], shape) > 0.5
    return {"fixed_presence": fixed, "material_presence": adaptive}


def extend(root, previous):
    from localization_metrics import load_mask

    from .data import load_normals, read

    train = load_normals(root / "train/good")
    train_hue = np.stack([hue(im) for im in train])
    val_hue = np.stack([hue(im) for im in load_normals(root / "validation/good")])
    paths = sorted(root.glob("test/*/*.png"))
    result = {}
    for seed, records in previous.items():
        rows = records["shared_transition"]
        result[seed] = {key: list(rows) for key in METHODS}
        net, regions = learn(train, train_hue, val_hue, seed)
        if not regions:
            continue
        for i, (path, row) in enumerate(zip(paths, rows, strict=True)):
            if row[2]:
                continue
            image = read(path)
            masks = predict(image, net, regions)
            if masks:
                shape = image.shape[:2]
                truth = (
                    np.zeros(shape, bool)
                    if row[0]
                    else load_mask(root, path.parent.name, path, shape)
                )
                for key, m in masks.items():
                    result[seed][key][i] = (
                        *row[:2],
                        m.sum(),
                        row[3],
                        (m & truth).sum(),
                    )
    return result
