"""Compare each proposed chip with the repeating surface across from it."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import shared_thread_damage as thread


@dataclass
class Candidate:
    mask: np.ndarray
    score: float
    depth: int
    supported: bool


def opposite(view, center):
    """Measure repeat strength in the two far bands of the same cross section."""
    if center < 16 or center + 16 > view.shape[1]:
        return False
    block = view[16:32, center - 16 : center + 16].astype("f")
    spectrum = abs(np.fft.rfft((block - block.mean(1, keepdims=True)) * np.hanning(32)))
    strength = spectrum[:, 6:9].max(1) / (1 + np.linalg.norm(spectrum, axis=1))
    return strength.reshape(2, 8).mean(1).max() > 0.28


def components(view, logits, warning, end):
    """Only score peaks with room for a full context window on the shaft."""
    _, labels, stats, _ = cv.connectedComponentsWithStats((logits > 0).astype("B"))
    for j in np.unique(labels[5, 30:163]):
        if not j:
            continue
        columns = np.flatnonzero(labels[5, 30:163] == j)
        index = columns[warning[columns].argmax()]
        # Aligned crops start 16 samples before the head. Allow a further
        # 16 for the head itself and 16 for the left half-window.
        if not 48 <= index + 30 <= end:
            continue
        x, _, w, h, _ = stats[j]
        mask = np.zeros_like(view)
        mask[:24] = labels == j
        yield Candidate(mask, float(warning[index]), int(h), opposite(view, x + w // 2))


@torch.no_grad()
def proposals(check, crop):
    if not thread.repeating(crop):
        return
    views = (crop, crop[::-1])
    inputs = torch.tensor(np.stack([thread.features(view) for view in views]))
    a, b = check.detector(inputs).numpy()
    warnings = cv.blur(((a + b[::-1]) / 2)[:, 30:163], (5, 1))
    for side, (view, logits) in enumerate(
        zip(views, check.segmenter(inputs).numpy(), strict=True)
    ):
        for item in components(view, logits, warnings[side], check.model.ends[-1]):
            if side:
                item.mask = item.mask[::-1]
            yield item


def limits(items):
    return max(a.score for a in items), max(a.depth for a in items)


MODES = ("score", "depth", "unverified", "joint")


@dataclass
class Context:
    check: thread.Damage
    verified: tuple | None
    all_parts: tuple | None

    @classmethod
    def learn(cls, model, images, valid, seed):
        rows, held = thread.Damage.aligned(model, images, valid)
        check = thread.Damage.fit(model, rows, held, seed)
        return cls.fit(check, rows + held) if check is not None else None

    @classmethod
    def fit(cls, check, rows):
        items = [a for p, _ in rows for a in proposals(check, p.crop)]
        supported = [a for a in items if a.supported]
        return (
            cls(check, limits(supported), limits(items))
            if supported
            else cls(check, None, None)
        )

    def select(self, crop):
        out = {name: np.zeros_like(crop) for name in MODES}
        if self.verified is None:
            return out
        for item in proposals(self.check, crop):
            if item.score > self.all_parts[0] and item.depth > self.all_parts[1]:
                out["unverified"] |= item.mask
            if not item.supported:
                continue
            score = item.score > self.verified[0]
            depth = item.depth > self.verified[1]
            if score:
                out["score"] |= item.mask
            if depth:
                out["depth"] |= item.mask
            if score and depth:
                out["joint"] |= item.mask
        return out

    def decide(self, rows, prior, *, compare=True):
        modes = MODES if compare else ("joint",)
        out = dict.fromkeys(("prior", "previous", *modes) if compare else modes, prior)
        if prior.any():
            return out
        if compare or self.verified is None:
            rows = list(rows)
            old = self.check.decide(rows, prior)["joint"]
            if compare:
                out["previous"] = old
            if self.verified is None:
                out.update(dict.fromkeys(modes, old))
                return out
        for name in modes:
            out[name] = prior.copy()
        for p, _ in rows:
            selected = self.select(p.crop)
            for name in modes:
                patch = selected[name]
                if patch.any():
                    out[name] |= thread.project(p, patch, prior.shape)
        return out

    def options(self, image, prior, *, compare=True):
        return self.decide(
            thread.poses(image, self.check.model), prior, compare=compare
        )


@dataclass
class Inspector:
    base: thread.Previous
    context: Context | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = thread.Previous.learn(sources, images, valid, seed)
        return cls(
            base, Context.learn(thread.strip.find_model(base), images, valid, seed)
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.context is None
            else self.context.options(image, prior, compare=False)["joint"]
        )
