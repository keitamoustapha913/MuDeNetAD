"""Learn surface marks from normal seams and synthetic strokes."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import mark_outline
from . import material_regions as regions
from .material_insert import ratings, sample
from .surface_coherence import region


def discover(train):
    features = np.stack([regions.features(regions.thumbnail(im)) for im in train])
    labels = regions.discover(features)
    if labels is None or labels.max() < 2:
        return None
    labels = cv.resize(
        labels.astype("B"), train[0].shape[1::-1], interpolation=cv.INTER_NEAREST
    )
    grad = np.mean([cv.absdiff(im[:, 1:], im[:, :-1]) for im in train[::8]], axis=0)
    strengths = []
    for k in range(1, int(labels.max()) + 1):
        mask = (labels[:, 1:] == k) & (labels[:, :-1] == k)
        if mask.any():
            strengths.append((grad[mask].mean(), k))
    if not strengths:
        return None
    part = labels == min(strengths)[1]
    color = np.mean([im[part].mean(0) for im in train[::8]], axis=0)
    if color.max() == color.min():
        return None
    return part, int(color.argmax()), int(color.argmin())


BASE_CANDIDATES = 12
WIDE_CANDIDATES = 24


def scan(im, area, hi, lo, *, candidates=BASE_CANDIDATES, brightness=False):
    fc = region(area)
    part = area[fc]
    if brightness:
        z = cv.cvtColor(im[fc], cv.COLOR_BGR2GRAY).astype("f")
    else:
        z = im[fc][:, :, hi].astype("f") - im[fc][:, :, lo]
    a = cv.blur(z, (3, 3))
    # strongest troughs
    d = cv.blur(a, (13, 13)) - a
    d[~part] = -1
    y, x = np.where((d == cv.dilate(d, np.ones((5, 5), "B"))) & (d > 0))
    top = d[y, x].argsort()[-100:]
    y, x = y[top], x[top]
    a[~part] = 0
    a = np.pad(a, 16)
    phi = np.arange(16) * np.pi / 16
    c, s = np.cos(phi), np.sin(phi)

    def at(t, u):
        return a[
            y[:, None] + 16 + np.rint(t * s + u * c).astype(int),
            x[:, None] + 16 + np.rint(t * c - u * s).astype(int),
        ]

    center = np.stack([at(t, 0) for t in range(-6, 7, 2)])
    sides = np.stack([at(t, j) for j in [-6, 6] for t in range(-6, 7, 2)])
    score = sides.mean(0) - center.mean(0) - sides.std(0) - center.std(0)
    out = []
    for i in score.max(1).argsort()[::-1][:candidates]:
        j = score[i].argmax()
        frame = (x[i] + fc[1].start, y[i] + fc[0].start, phi[j])
        out.append((frame, sample(im, frame)[24:57]))
    return out


@torch.no_grad()
def hard_examples(model, negatives):
    """Rank healthy patches without updating normalization statistics."""
    training = model.training
    model.eval()
    try:
        scores = torch.cat([model(x)[:, 0] for x in negatives.split(128)])
        return scores.topk(max(1, len(scores) // 50)).indices
    finally:
        model.train(training)


@torch.random.fork_rng(devices=[])
def train_verify(train, negatives, part, seed, *, mine=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    points = np.argwhere(part)
    views = []
    for im in train:
        for y, x in points[rng.integers(len(points), size=6)]:
            views.append(sample(im, (x, y, rng.uniform(0, np.pi)))[24:57])

    def tensor(data):
        return torch.from_numpy(np.stack(data)).permute(0, 3, 1, 2).float() / 255

    x = tensor(views)
    neg = tensor(negatives)
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.SiLU(),
        nn.Conv2d(8, 12, 3, stride=2, padding=1),
        nn.BatchNorm2d(12),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, stride=(2, 1), padding=1),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d((3, 5)),
        nn.Flatten(),
        nn.Linear(180, 1),
    ).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    n = 32

    def rand():
        return torch.rand(n, 1, 1)

    for step in range(500):
        if step == 320:
            opt.param_groups[0]["lr"] = 0.0008
        images = x[torch.randint(len(x), (n,))]
        normal = neg[torch.randint(len(neg), (n,))]
        # After warmup, sample a quarter of the negative batch from
        # the two percent most often mistaken for synthetic damage.
        if mine and step >= 200:
            if step % 50 == 0:
                hard = hard_examples(model, neg)
            normal[: n // 4] = neg[hard[torch.randint(len(hard), (n // 4,))]]
        u = torch.arange(-16, 17)[None, :, None] + (rand() - 0.5) * 8
        v = (
            torch.arange(-10, 11)[None, None, :]
            + (rand() - 0.5) * 2
            + (rand() - 0.5) * 0.25 * u
        )
        mask = (
            (abs(u) - (4 + rand() * 9)).clip(0) ** 2 + v**2 < (1.5 + rand() * 2.2) ** 2
        ).float()
        alpha = nn.functional.avg_pool2d(mask, 3, 1, 1)
        blur = rand()
        for _ in range(3):
            alpha = alpha + blur * (nn.functional.avg_pool2d(alpha, 3, 1, 1) - alpha)
        color = (0.10 + 0.32 * rand())[:, None] + torch.rand(n, 3, 1, 1) * 0.16
        paint = color + 0.025 * torch.randn_like(images)
        edited = images + (paint - images) * alpha[:, None]
        logits = model(
            torch.cat([normal, edited]).contiguous(memory_format=torch.channels_last)
        )[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, torch.arange(2 * n).ge(n).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def restore(mask, frame, shape):
    _, labels = cv.connectedComponents((mask > 0).astype("B"))
    k = labels[16, 10]
    if not k:
        return np.zeros(shape, bool)
    x, y, a = frame
    c, s = np.cos(a), np.sin(a)
    mapping = np.float32([[-s, c, x + 10 * s - 16 * c], [c, s, y - 10 * c - 16 * s]])
    return (
        cv.warpAffine(
            (labels == k).astype("B"), mapping, shape[::-1], flags=cv.INTER_NEAREST
        )
        > 0
    )


def outline(patch, frame, shape, hi, lo):
    z = patch[:, :, hi].astype("f") - patch[:, :, lo]
    z = cv.GaussianBlur(z, (3, 3), 0)
    _, mask = cv.threshold(
        np.clip(z, 0, 255).astype("B"), 0, 1, cv.THRESH_OTSU | cv.THRESH_BINARY_INV
    )
    return restore(mask, frame, shape)


def best_pair(hits, net):
    if len(hits) < 2:
        return 0.0, ()
    frames, patches = zip(*hits)
    z = ratings(net, patches)
    confidence = np.exp(-np.logaddexp(-z, 0))
    x, y, a = np.asarray(frames).T
    dx = x[:, None] - x
    dy = y[:, None] - y
    # Allow lateral drift up to half the minimum center separation.
    residual = abs(dx * np.sin(a[:, None]) - dy * np.cos(a[:, None]))
    allowed = (np.hypot(dx, dy) > 16) & (residual < 8) & (residual.T < 8)
    score = np.where(allowed, confidence[:, None] * confidence, 0.0)
    i, j = np.unravel_index(score.argmax(), score.shape)
    return float(score[i, j]), (hits[i], hits[j])


def distinct_masks(hits, net, area, hi, lo, *, accepted_hits=None):
    """Keep the highest-scoring outline when multiple views cover the same mark."""
    if not hits:
        return []
    scores = ratings(net, [p for _, p in hits])
    occupied = np.zeros_like(area)
    accepted = []
    for i in np.argsort(-scores):
        if scores[i] <= 0:
            break
        frame, patch = hits[i]
        mask = outline(patch, frame, area.shape, hi, lo) & area
        if mask.any() and not (mask & occupied).any():
            occupied |= mask
            accepted.append((float(scores[i]), mask))
            if accepted_hits is not None:
                accepted_hits.append(hits[i])
    return accepted


def calibrate(groups, net, area, hi, lo):
    # Different ranks have very different healthy score ranges.
    limits = []
    for hits in groups:
        for i, (score, _) in enumerate(distinct_masks(hits, net, area, hi, lo)):
            if i == len(limits):
                limits.append(score)
            else:
                limits[i] = max(limits[i], score)
    return tuple(limits)


def excess(marks, limits, *, accepted_hits=None, refiner=None, area=None):
    """Return the largest unusually confident group of distinct marks."""
    for i in reversed(range(len(marks))):
        if i >= len(limits) or marks[i][0] > limits[i]:
            masks = [mask for _, mask in marks[: i + 1]]
            if refiner is not None:
                model, level = refiner
                selected = accepted_hits[: i + 1]
                fields = mark_outline.logits(model, [p for f, p in selected])
                for j, ((frame, _), field) in enumerate(
                    zip(selected, fields, strict=True)
                ):
                    refined = restore(field > level, frame, area.shape) & area
                    if refined.any():
                        masks[j] = refined
            return np.logical_or.reduce(masks)
    return None


class ReflectedScores(nn.Module):
    """Average over both directions of each axis in the local patch frame."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.stack(
            [self.net(view) for view in (x, x.flip(2), x.flip(3), x.flip((2, 3)))]
        ).mean(0)


@dataclass
class Marks:
    area: np.ndarray
    hi: int
    lo: int
    net: nn.Module
    limit: float | None
    rank_limits: tuple[float, ...] | None = None

    fallback: tuple[nn.Module, tuple[float, ...]] | None = None

    candidates: int = BASE_CANDIDATES
    refiner: tuple[nn.Module, float] | None = None
    revisit: bool = False

    @classmethod
    def fit(
        cls,
        train,
        valid,
        seed,
        *,
        aligned=False,
        mine=True,
        wide=True,
        refine=False,
        revisit=False,
    ):
        if min(len(train), len(valid)) < 5:
            return None
        found = discover(train)
        if found is None:
            return None
        # Keep the original ranking model and its training distribution fixed.
        expand = wide and mine and not aligned
        candidates = WIDE_CANDIDATES if expand else BASE_CANDIDATES
        groups = [
            scan(im, *found, candidates=candidates)
            for batch in (train, valid)
            for im in batch
        ]
        hits = [group[:BASE_CANDIDATES] for group in groups]
        negatives = [p for group in hits[: len(train)] for _, p in group]
        if not negatives:
            return None
        net = train_verify(train, negatives, found[0], seed)
        if not aligned:
            fallback = None
            if mine:
                patches = [p for group in groups[: len(train)] for _, p in group]
                specialist = train_verify(train, patches, found[0], seed, mine=True)
                if expand:
                    specialist = ReflectedScores(specialist).eval()
                fallback = (specialist, calibrate(groups, specialist, *found))
            return cls(
                *found,
                net,
                None,
                calibrate(hits, net, *found),
                fallback,
                candidates,
                mark_outline.fit(train, valid, found[0], seed) if refine else None,
                revisit and refine and expand,
            )
        limit = max(0.5, max(best_pair(group, net)[0] for group in hits))
        return cls(*found, net, limit)

    def revisit_candidates(self, hits, mask):
        """Reconsider positive views only after the calibrated decision."""
        if mask is None or not hits or self.refiner is None or self.fallback is None:
            return mask
        scores = ratings(self.fallback[0], [patch for _, patch in hits])
        positive = [hit for hit, score in zip(hits, scores, strict=True) if score > 0]
        if not positive:
            return mask
        net, level = self.refiner
        fields = mark_outline.logits(net, [patch for _, patch in positive])
        combined = mask.copy()
        for (frame, _), field in zip(positive, fields, strict=True):
            combined |= restore(field > level, frame, self.area.shape) & self.area
        return combined

    def propose(self, im):
        hits = scan(im, self.area, self.hi, self.lo, candidates=self.candidates)
        if self.rank_limits is not None:

            def detect(group, net, limits):
                accepted = []
                marks = distinct_masks(
                    group, net, self.area, self.hi, self.lo, accepted_hits=accepted
                )
                return excess(
                    marks,
                    limits,
                    accepted_hits=accepted,
                    refiner=self.refiner,
                    area=self.area,
                )

            mask = detect(hits[:BASE_CANDIDATES], self.net, self.rank_limits)
            if mask is None and self.fallback is not None:
                mask = detect(hits, *self.fallback)
            return self.revisit_candidates(hits, mask) if self.revisit else mask
        score, pair = best_pair(hits, self.net)
        if score <= self.limit:
            return None
        masks = [outline(p, f, self.area.shape, self.hi, self.lo) for f, p in pair]
        if not all(m.any() for m in masks):
            return None
        return (masks[0] | masks[1]) & self.area

    def fill(self, im, prior):
        if prior.any():
            return prior
        mask = self.propose(im)
        return prior if mask is None else mask
