"""Discover reliable material partitions by predicting the source of normal patches."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .patch_origin import cluster, density, fit, inputs, mix


def agreement(labels, predictions, count):
    return np.stack(
        [(predictions[:, labels == j] == j).mean(1) for j in range(count)], 1
    )


def choose(candidates):
    valid = [
        k
        for k, v in candidates.items()
        if v["agreement"] > 0.90 and sum(v["variable"]) >= 2
    ]
    return max(valid, default=None)


@dataclass
class AdaptiveOrigin:
    net: torch.nn.Module
    center: np.ndarray
    scale: np.ndarray
    labels: np.ndarray
    codes: np.ndarray
    variable: np.ndarray
    coverage: np.ndarray
    banks: dict
    minima: dict

    @property
    def active(self):
        return True  # learn returns None when no partition passes validation.

    @classmethod
    @torch.no_grad()
    def learn(cls, train, val, seed):
        x = np.stack([inputs(im) for im in train[::4]])
        with torch.enable_grad():
            net, a, b = fit(x, seed)

        def predict(v):
            return net(torch.from_numpy((v - a) / b)).softmax(-1).numpy()

        mu = np.mean([predict(v) for v in x[::3]], 0)
        samples = np.sqrt(mu.reshape(-1, 64))
        held = np.sqrt(np.stack([predict(inputs(im)).reshape(-1, 64) for im in val]))
        temporal = x[..., :3].var(0).mean(-1).ravel()
        detail = ((x[..., :3] - x[..., 6:9]) ** 2).mean((0, 3)).ravel()
        candidates = {}
        fits = {}
        for count in range(2, 9):
            cv.setRNGSeed(seed)
            ids, c = cluster(samples, count, 12)
            ids = ids.ravel()
            codes = c / np.linalg.norm(c, axis=1, keepdims=True)
            scores = agreement(ids, (held @ codes.T).argmax(-1), count)
            variable = np.array(
                [
                    temporal[ids == j].mean() > 2 * detail[ids == j].mean()
                    for j in range(count)
                ]
            )
            candidates[count] = {
                "agreement": float(scores.min(1).mean()),
                "variable": variable.tolist(),
                "sizes": np.bincount(ids).tolist(),
            }
            fits[count] = (
                ids.reshape(mu.shape[:2]),
                codes,
                variable,
                scores.min(0) - 3 * scores.std(0),
            )
        selected = choose(candidates)
        evidence = {"candidates": candidates, "selected": selected}
        if selected is None:
            return None, evidence
        model = cls(net, a, b, *fits[selected], {}, {})
        rng = np.random.default_rng(seed)
        cv.setRNGSeed(seed)
        for j in np.flatnonzero(model.variable):
            region = model.labels == j
            v = np.stack([mix(im)[region] for im in x]).reshape(-1, 6)
            model.banks[j] = cluster(v[rng.choice(len(v), 30000)], 12)[1]
        masses = [model.mass(inputs(im)) for split in (train, val) for im in split]
        model.minima = {j: np.min([m[j] for m in masses], 0) for j in model.banks}
        return model, evidence

    def mass(self, v):
        colors = mix(v)
        return {j: density(colors, self.labels == j, d) for j, d in self.banks.items()}

    @torch.no_grad()
    def masks(self, image):
        v = inputs(image)
        posterior = (
            self.net(torch.from_numpy((v - self.center) / self.scale))
            .softmax(-1)
            .numpy()
        )
        predicted = (np.sqrt(posterior) @ self.codes.T).argmax(2)
        score = agreement(self.labels, predicted[None], len(self.codes))[0]
        weak = score < self.coverage
        wrong = predicted != self.labels
        local = weak[self.labels] & wrong
        shortage = np.zeros_like(local)
        for j, row in self.mass(v).items():
            if not weak[j] and ((row + 0.1) < 0.5 * (self.minima[j] + 0.1)).any():
                shortage |= self.labels == j
        masks = {
            "local": local,
            "missing": shortage,
            "both": local | shortage,
            "whole": weak[self.labels] | shortage,
        }
        return {
            k: cv.resize(
                np.uint8(m), image.shape[1::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
            for k, m in masks.items()
            if m.any()
        }

    def predict(self, image, previous):
        return self.masks(image).get("both", previous)
