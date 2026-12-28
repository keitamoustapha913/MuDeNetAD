"""Evaluate learned intensity distributions on healthy validation photographs."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import site_exposure as exposure
from .data import load_normals
from .five_product_audit import COUNTS


def single(t):
    a = t.min(3) / 255
    mu = a.mean(0)
    sd = a.std(0).clip(min=0.003)
    half = np.full_like(mu, 0.5)
    return np.stack([mu, mu, sd, sd, half, half], 2)


def independent(t, steps=12):
    a = t.min(3) / 255
    mu = a.mean(0)
    sd = a.std(0).clip(min=0.003)
    m = np.stack(
        [mu - sd, mu + sd, sd, sd, np.full_like(mu, 0.5), np.full_like(mu, 0.5)], 2
    )
    for _ in range(steps):
        low, high, s, d, u, v = m.transpose(2, 0, 1)
        odds = (
            np.log(v * s / (u * d))
            + 0.5 * ((a - low) / s) ** 2
            - 0.5 * ((a - high) / d) ** 2
        )
        p = 1 / (1 + np.exp(-odds.clip(-30, 30)))
        v = p.mean(0).clip(1e-6, 1 - 1e-6)
        u = 1 - v
        low = ((1 - p) * a).mean(0) / u
        high = (p * a).mean(0) / v
        s = np.sqrt(((1 - p) * (a - low) ** 2).mean(0) / u).clip(min=0.003)
        d = np.sqrt((p * (a - high) ** 2).mean(0) / v).clip(min=0.003)
        m = np.stack([low, high, s, d, u, v], 2)
    return m


def nll(m, obs):
    a = obs.min(3) / 255
    z = m[:, :, 2:4].clip(min=0.003)
    log_weight = np.log(m[:, :, 4:].clip(min=1e-8)) - np.log(z)
    probs = (
        log_weight[None] - 0.5 * ((a[:, :, :, None] - m[None, :, :, :2]) / z[None]) ** 2
    )
    return -np.logaddexp(probs[:, :, :, 0], probs[:, :, :, 1]).mean(0) + 0.5 * np.log(
        2 * np.pi
    )


def run(roots, seeds, rotate=False):
    if len(roots) != len(COUNTS) or {r.name for r in roots} != COUNTS.keys():
        raise ValueError("Supply the five collections exactly once")
    for root in roots:
        train = load_normals(root / "train/good")
        t = exposure.downsample(train)
        v = exposure.downsample(load_normals(root / "validation/good"))
        for label in ("single", "independent", *seeds):
            if label == "single":
                m = single(t)
            elif label == "independent":
                m = independent(t)
            else:
                m = exposure.fit(t, label)
            support = exposure.discover(m, train)
            if rotate and support is not None and isinstance(label, int):
                rotated = exposure.fit(np.rot90(t, axes=(1, 2)).copy(), label)
                back = exposure.discover(np.rot90(rotated, -1, axes=(0, 1)), train)
                iou = (
                    0.0
                    if back is None
                    else (support.region & back.region).sum()
                    / (support.region | back.region).sum()
                )
                print(
                    root.name, label, "rotation IoU", round(float(iou), 5), flush=True
                )
            print(
                root.name,
                label,
                round(float(nll(m, v).mean()), 4),
                None
                if support is None
                else (int(support.region.sum()), support.scale, support.cut),
                flush=True,
            )
        del train


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument("--rotate", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 13])
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    run(**vars(parser.parse_args()))
