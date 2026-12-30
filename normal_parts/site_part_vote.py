"""Check agreement between aligned component detail and surrounding appearance."""

import numpy as np

from . import atlas, discovery
from . import site_variant_templates as vt


def common_boxes(boxes, labels, shape):
    """Intersect the median detected rectangle from each healthy appearance group."""
    means = np.stack([np.median(boxes[labels == i], 0) for i in np.unique(labels)])
    lo = np.max(means[:, :, :2] - means[:, :, 2:4] / 2, 0)
    hi = np.min(means[:, :, :2] + means[:, :, 2:4] / 2, 0)
    common = np.rint(np.column_stack([lo, hi - lo])).astype(int)
    if (
        np.min(common[:, 2:]) < 8
        or (common[:, :2] < 0).any()
        or (common[:, :2] + common[:, 2:] > np.array(shape[::-1])).any()
    ):
        return None
    return common


def classify(data, labels, seed):
    n = len(labels)
    z = (data - data[:n].mean(0)) / data[:n].std(0).clip(0.1)
    net = vt.fit(z[:n], labels, seed)
    return vt.predict(net, z)


def infer_part(train, query, boxes, seed):
    labels = discovery.appearance_modes(train, seed)
    if not labels.max():
        return None
    common = common_boxes(boxes, labels, train.shape[1:3])
    if common is None:
        return None
    n = len(train)
    images = np.concatenate([train, query])
    features = np.stack([atlas.detail(im) for im in images])
    yy, xx = np.indices(train.shape[1:3])
    outer = np.ones_like(xx, bool)
    scores = []
    for box in common:
        u, v, w, h = box
        outer &= ~((np.abs(xx - u - w / 2) < w / 2) & (np.abs(yy - v - h / 2) < h / 2))
        a = atlas.Atlas(features[:n], labels, box)
        values = np.stack([a.match(im)[0] for im in features])
        scores.append((values, classify(values, labels, seed)))
    if not outer.any():
        return None
    hist = np.stack([discovery.histogram(im[outer].reshape(-1, 1, 3)) for im in images])
    scene = classify(hist, labels, seed)
    return labels, scores, scene, outer


def conflicts(train, m, inputs):
    """Calibrate with training and validation rows before comparing test votes."""
    labels, scores, scene, outer = inputs
    h = len(train) + m
    avg = vt.averages(train, labels)
    variation = avg.std(0).mean(2)
    spread = atlas.salient(np.sqrt(variation))
    strict = atlas.salient(variation)
    flags = np.zeros((len(scene) - h, 4), bool)
    for sim, learned in scores:
        confidence = sim.max(1)
        for k, chosen in enumerate((sim.argmax(1), learned)):
            if np.any(scene[:h] != chosen[:h]):
                continue
            mismatch = scene[h:] != chosen[h:]
            flags[:, k] |= mismatch
            flags[:, k + 2] |= mismatch & (confidence[h:] >= confidence[:h].min())
    masks = flags[:, :, None, None] & spread
    return np.concatenate(
        [masks, flags[:, 3:, None, None] & strict, masks[:, 3:] & outer], 1
    )


POLICIES = (
    "contents",
    "direct",
    "neural",
    "direct_strong",
    "neural_strong",
    "strict",
    "exterior",
)


def compare(train, val, test, boxes, seed):
    inputs = infer_part(train, np.concatenate([val, test]), boxes, seed)
    if inputs is None:
        return np.zeros((len(test), len(POLICIES) - 1, *train.shape[1:3]), bool)
    return conflicts(train, len(val), inputs)
