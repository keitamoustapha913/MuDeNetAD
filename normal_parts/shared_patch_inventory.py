"""Locate changes in whole-photo quantities of learned visual patterns."""

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

from .data import read
from .shared_patch_transfer import describe
from .shared_patch_transfer_report import evaluate_fields


@dataclass
class Vocabulary:
    center: np.ndarray
    scale: np.ndarray
    words: np.ndarray

    @classmethod
    def learn(cls, samples, seed, size=32):
        x = np.concatenate(samples)
        center, scale = x.mean(0), x.std(0).clip(min=1e-4)
        cv.setRNGSeed(seed)
        _, _, words = cv.kmeans(
            (x - center) / scale,
            size,
            None,
            (cv.TERM_CRITERIA_MAX_ITER, 20, 0),
            1,
            cv.KMEANS_PP_CENTERS,
        )
        return cls(center, scale, words)

    def encode(self, patches):
        x = (patches - self.center) / self.scale
        logits = 2 * x @ self.words.T - (self.words**2).sum(1)
        weights = np.exp(logits - logits.max(-1, keepdims=True))
        return weights / weights.sum(-1, keepdims=True)


@dataclass
class Inventory:
    expected: np.ndarray
    precision: np.ndarray

    @classmethod
    def learn(cls, encoded):
        expected = np.zeros_like(encoded[0], dtype=float)
        totals = []
        for field in encoded:
            expected += field
            totals.append(field.mean((0, 1), dtype=float))
        covariance = np.cov(totals, rowvar=False)
        ridge = np.eye(len(covariance)) * (0.05 * covariance.diagonal().mean() + 1e-12)
        return cls(expected / len(totals), np.linalg.inv(covariance + ridge))

    def contributions(self, field):
        delta = field - self.expected
        change = delta.mean((0, 1))
        return delta @ (self.precision @ change)

    def maps(self, field):
        delta = field - self.expected
        return {
            "local": cv.blur(np.linalg.norm(delta, axis=2), (5, 5)),
            "inventory": cv.blur(self.contributions(field), (5, 5)),
        }


def collect(root):
    paths = sorted(root.glob("train/good/*.png"))
    if len(paths) < 192:
        raise ValueError("Need 192 normal photos")
    return np.stack([describe(read(p))[::2, ::2] for p in paths[:192]])


def run(roots, seeds=(42, 7)):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Expected five different collections")
    train = [collect(root) for root in roots]
    rng = np.random.default_rng(42)
    samples = [
        np.vstack(
            [rng.choice(p.reshape(-1, 6), 256, replace=False) for p in batch[:96]]
        )
        for batch in train
    ]
    for seed in seeds:
        vocab = Vocabulary.learn(samples, seed)
        for root, batch in zip(roots, train, strict=True):
            model = Inventory.learn([vocab.encode(p) for p in batch[96:]])

            def predict(image, model=model, vocab=vocab):
                return model.maps(vocab.encode(describe(image)[::2, ::2]))

            yield from evaluate_fields(root, predict, seed)


if __name__ == "__main__":
    cv.setNumThreads(1)
    for line in run(list(map(Path, sys.argv[1:]))):
        print(line, flush=True)
