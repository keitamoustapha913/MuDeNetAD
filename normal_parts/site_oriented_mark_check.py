"""Measure standalone detection of long marks on altered validation images."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .site_material_codes import MaterialCodes
from .site_oriented_mark import OrientedMark
from .site_region_inventory import clean_parts


def challenge(images, regions):
    rng = np.random.default_rng(312)
    choices = np.argwhere(np.logical_or.reduce(regions))
    for image in images:
        center = choices[rng.integers(len(choices))][::-1] * 2
        theta = rng.uniform(0, np.pi)
        offset = np.rint(
            np.array([np.cos(theta), np.sin(theta)]) * rng.uniform(26, 39)
        ).astype(int)
        width = int(rng.integers(2, 7))
        value = rng.uniform(15, 60)
        mask = np.zeros(image.shape[:2], "B")
        cv.line(mask, center - offset, center + offset, 255, width, cv.LINE_AA)
        alpha = cv.GaussianBlur(mask, (5, 5), 0.9).astype("f") / 255
        altered = image + (value - image.astype("f")) * alpha[..., None]
        yield np.clip(altered, 0, 255).astype("B"), mask > 127


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    regions = None
    for seed in (42, 7):
        material = MaterialCodes.learn(train, validation, seed)
        if material is None:
            raise ValueError("No material regions discovered")
        model = OrientedMark.learn(clean_parts(material.parts), train, validation, seed)
        if model is None:
            raise ValueError("No eligible material interiors")
        if regions is None:
            regions = model.regions
        dice = []
        for image, truth in challenge(validation, regions):
            pred = model.predict(image, np.zeros_like(truth))
            dice.append(200 * (pred & truth).sum() / (pred.sum() + truth.sum()))
        print(seed, len(dice), np.count_nonzero(dice), float(np.mean(dice)))


if __name__ == "__main__":
    main()
