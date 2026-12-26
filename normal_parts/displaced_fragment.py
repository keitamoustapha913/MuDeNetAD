"""Practice locating both the gap and the displaced material of a broken motif."""

import cv2 as cv
import numpy as np


def displaced(image, center, rng, erase):
    origin = rng.uniform(21, 43, 2)
    transform = cv.getRotationMatrix2D(
        tuple(center), rng.uniform(-180, 180), rng.uniform(0.9, 1.1)
    )
    transform[:, 2] += origin - center
    crop = cv.warpAffine(image, transform, (64, 64), borderMode=cv.BORDER_REFLECT)
    if not erase:
        return crop, np.zeros((64, 64), "f")
    y, x = np.ogrid[:64, :64]
    u, v = x - origin[0], y - origin[1]
    theta = rng.uniform(-np.pi, np.pi)
    axis = np.array([np.cos(theta), np.sin(theta)])
    along = u * axis[0] + v * axis[1]
    radial = u * u + v * v
    background = np.median(crop[radial < 3**2], axis=0)
    fill = background + rng.uniform(-9, 9) + rng.normal(0, 2, (64, 64, 1))
    segment = (along > rng.uniform(-2, 8)) & (radial < rng.uniform(11, 14) ** 2)
    weight = (np.linalg.norm(crop.astype("f") - background, axis=2) / 65).clip(0, 1)
    source = cv.GaussianBlur(np.float32(segment * weight), (3, 3), 0.55)
    damaged = crop + source[..., None] * (fill - crop)
    pivot = origin + np.array([-axis[1], axis[0]]) * rng.choice([-9, 9])
    turn = cv.getRotationMatrix2D(tuple(pivot), rng.uniform(-65, 65), 1.0)
    turn[:, 2] += rng.uniform(-7, 7, 2)
    moved = cv.warpAffine(source, turn, (64, 64))
    material = cv.warpAffine(crop, turn, (64, 64))
    damaged += moved[..., None] * (material.astype("f") - damaged)
    return np.uint8(damaged.clip(0, 255)), np.maximum(source, moved)
