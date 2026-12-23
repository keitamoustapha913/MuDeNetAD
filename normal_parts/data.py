"""Normal image ingestion and translation registration without product coordinates."""

from pathlib import Path

import cv2 as cv
import numpy as np


def read(path: Path, long_edge=640):
    image = cv.imread(str(path))
    if image is None:
        raise ValueError(f"Unable to decode {path}")
    shape = tuple(
        max(1, round(d * long_edge / max(image.shape[:2]))) for d in image.shape[:2]
    )
    return cv.resize(image, shape[::-1], interpolation=cv.INTER_AREA)


def load_normals(folder):
    paths = sorted(folder.glob("*.png"))
    if len(paths) < 8:
        raise ValueError("Need at least eight normal images")
    return np.stack([read(path) for path in paths])


def edges(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32)
    return cv.magnitude(
        cv.Sobel(gray, cv.CV_32F, 1, 0), cv.Sobel(gray, cv.CV_32F, 0, 1)
    )


def translate(image, shift):
    return cv.warpAffine(
        image,
        np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]),
        image.shape[1::-1],
        borderMode=cv.BORDER_REFLECT,
    )


def silhouette(image):
    # Estimate the background from the image boundary in each view.
    border = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    deviation = np.linalg.norm(
        image.astype("f") - np.median(border, axis=0).astype("f"), axis=2
    )
    background = np.linalg.norm(border - np.median(border, axis=0), axis=1)
    threshold = max(np.percentile(background, 98), np.percentile(deviation, 95) * 0.08)
    binary = np.uint8(deviation > threshold)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11))
    mask = cv.morphologyEx(binary, cv.MORPH_CLOSE, kernel)
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    region = np.zeros_like(mask)
    for c in contours:
        if cv.contourArea(c) > 0.01 * mask.size:
            cv.drawContours(region, [c], -1, 1, -1)
    return cv.GaussianBlur(region.astype("f"), (9, 9), 2)


def pose(image, template):
    edge = silhouette(image)
    margin = round(min(edge.shape) * 0.12)
    similarity = cv.matchTemplate(
        edge, template[margin:-margin, margin:-margin], cv.TM_CCORR_NORMED
    )
    _, _, _, (x, y) = cv.minMaxLoc(similarity)
    return (margin - x, margin - y)


def register(images):
    template = silhouette(images[0])
    for _ in range(2):
        shifts = np.array([pose(im, template) for im in images])
        shifts -= np.rint(np.median(shifts, axis=0)).astype(int)
        registered = np.stack(
            [translate(im, shift) for im, shift in zip(images, shifts)]
        )
        template = np.mean([silhouette(im) for im in registered], axis=0)
    return registered, template, shifts
