"""Estimate local deviations from normal aligned bottle surfaces."""

import cv2 as cv
import numpy as np


def appearance(patch):
    b, g, r = cv.split(cv.GaussianBlur(patch.astype("f"), (9, 9), 2))
    return np.stack([(r + g + b) / 3, r - b, g - b], axis=2)


def fit_neck(patches):
    samples = np.stack([appearance(p) for p in patches])
    center = np.median(samples, axis=0)
    scale = np.median(np.abs(samples - center), axis=0) * 1.4826
    return center, np.maximum(scale, np.array([9, 6, 5], dtype="f"))


def neck_map(patch, reference):
    center, scale = reference
    z = np.max(abs(appearance(patch) - center) / scale, axis=2)
    return np.minimum(cv.blur(z, (5, 5)) / 8, 1)


def layer_mask(im, reference, visible, top):
    # Estimate the lower boundary of a changed colour from the central
    # column of liquid, avoiding specular highlights on the glass walls.
    delta = np.median(reference[:, 135:185] - im[:, 135:185], axis=1)
    profile = np.linalg.norm(delta, axis=1)
    peak = np.median(profile[172:211])
    rows = np.flatnonzero(
        cv.blur(profile.reshape(-1, 1), (1, 15)).ravel()[190 : top[2] - 55]
        < max(60, 0.48 * peak)
    )
    bottom = 190 + rows[0] if len(rows) else top[2] - 53
    # For a deep layer the central column becomes occluded by the
    # paper. Continue along the visible strips on either side while
    # a coherent colour shift persists.
    if np.median(profile[250:270]) > 0.6 * peak and bottom >= top[2] - 65:
        sides = np.stack(
            [
                np.median(reference[:, x : x + 10, 1] - im[:, x : x + 10, 1], axis=1)
                for x in (92, 218)
            ]
        )
        shift = cv.blur(sides, (21, 1))
        active = np.max(shift, axis=0) > 25
        ends = np.flatnonzero(~active[bottom : top[2] + 53])
        bottom = bottom + ends[0] if len(ends) else top[2] + 53
    return visible & (np.arange(len(im))[:, None] < bottom)


def surface_evidence(patch, reference):
    # Reject isolated reflections and variation along the normal meniscus.
    evidence = neck_map(patch, reference)
    evidence[230:] = 0
    support = evidence.copy()
    support[115:135] = 0
    _count, _labels, stats, _ = cv.connectedComponentsWithStats(
        (support >= 0.625).astype("uint8")
    )
    areas = stats[1:, cv.CC_STAT_AREA]
    if not len(areas) or areas.max() < 150:
        return evidence * 0.4
    seeds = (support >= 0.625).astype("uint8")
    connected = cv.dilate(seeds, cv.getStructuringElement(cv.MORPH_ELLIPSE, (19, 35)))
    evidence *= np.where(connected, 1, 0.4)
    broad = cv.morphologyEx(
        evidence, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 21))
    )
    return cv.dilate(broad, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))


def missing_ink(features, template):
    # Compare ink occupancy after smoothing to tolerate one-pixel offsets.
    actual = cv.GaussianBlur(features, (5, 5), 1)
    target = cv.GaussianBlur(template, (5, 5), 1)
    gap = np.maximum(target - cv.dilate(actual, np.ones((5, 3), "uint8")), 0)
    return np.minimum(cv.dilate(cv.blur(gap, (5, 5)), np.ones((5, 5), "uint8")) / 40, 1)


def exposed_liquid(im, reference, x, y):
    # A normally uniform gap between printed labels permits detecting
    # foreign material and localized changes in liquid colour.
    delta = cv.blur(np.abs(im.astype("f") - reference), (11, 11)).mean(2)
    result = np.zeros(delta.shape, "f")
    if y > x:
        result[x:y, 110:210] = np.minimum(delta[x:y, 110:210] / 55, 1)
    return result
