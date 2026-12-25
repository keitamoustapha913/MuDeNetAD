"""Estimate object extent and predict it from the other aligned objects."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .completion import CompletionNet
from .context import ContextNet
from .multiplicity import MultiplicityNet
from .periodicity import PeriodNet, footprint
from .texture import SAMPLES_PER_RADIUS, spectrum, strips


def recurring_count(rows, periods, seed=42):
    """Infer how many ranked candidates consistently carry the normal texture."""
    if not periods or not rows:
        return 0
    width = max((len(pair[0]) for pair in rows if pair is not None), default=0)
    if not width:
        return 0
    power = np.zeros((len(rows), width + 1))
    for j, pair in enumerate(rows):
        if pair is not None:
            _, crops = pair
            power[j, : len(crops)] = spectrum(crops)[:, periods].max(1)
    model = MultiplicityNet.learn(power, seed)
    return 0 if model is None else model.count


def permuted_context(codes, seed):
    """Vary the position of each instance so rank does not encode class."""
    count = codes.shape[1]
    if count == 2:
        return np.concatenate([codes, codes[:, ::-1]])
    # Guarantee that every class appears in every slot. Random shuffles
    # alone can leave a rare class out of one slot entirely.
    rng = np.random.default_rng(seed)
    rotations = [np.roll(codes, j, axis=1) for j in range(count)]
    shuffled = [
        np.take_along_axis(
            codes, rng.random(codes.shape[:2]).argsort(1)[..., None], axis=1
        )
        for _ in range(count)
    ]
    return np.concatenate(rotations + shuffled)


class ContinuationNet(nn.Module):
    """Learn whether the same surface continues beyond a candidate endpoint."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 12, 5, stride=(2, 1)),
            nn.SiLU(),
            nn.Conv2d(12, 16, 3, stride=(2, 1)),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3),
            nn.SiLU(),
            nn.Conv2d(16, 1, 1),
        )

    def forward(self, x):
        return self.net(x[:, None]).mean((1, 2))

    @classmethod
    def fit(cls, crops, lengths, seed):
        torch.manual_seed(seed)
        model = cls()
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        lo, hi = np.sort(lengths).round().astype(int)
        model.start = lo
        model.block = (hi - lo) // 5
        # The output at index zero sees a nine-column window centered at four.
        left = max(0, lo - model.block - 4)
        data = torch.tensor(crops[..., left:], dtype=torch.float32) / 128 - 1
        kinds = torch.arange(48) % 2
        position = torch.arange(data.shape[-1] - 8) + left + 4
        target = (position < torch.tensor(lengths)[kinds, None]).float()
        target[:8] = 0
        for step in range(450):
            x = data[torch.randint(len(data), (48,)), kinds]
            if step % 2:
                x = x.flip(1)
            # Blank out longitudinal detail in hard negatives while retaining
            # their brightness. A nearby surface can be just as reflective.
            x[:8] = nn.functional.avg_pool2d(x[:8], (1, 9), 1, (0, 4))
            x += torch.randn(len(x), 1, 1) * 0.25
            loss = nn.functional.binary_cross_entropy_with_logits(model(x), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()

    @torch.no_grad()
    def evidence(self, image, lines, radius):
        # Search one angular step on either side of the initial template pose.
        direction = lines[:, 4:] - lines[:, 2:4]
        poses = []
        for angle in range(-6, 7, 2):
            tilted = lines.copy()
            tilted[:, 4:] = (
                lines[:, 2:4]
                + direction @ cv.getRotationMatrix2D((0, 0), angle, 1)[:, :2]
            )
            poses.append(tilted)
        crops = strips(image, np.concatenate(poses), radius)
        prob = self(torch.from_numpy(crops) / 128 - 1).sigmoid().numpy()
        prob = prob.reshape(len(poses), len(lines), -1)
        core = prob[:, :, self.start // 2 - 2 : self.start - self.block - 4].mean(2)
        # A long template can end inside the last four columns, where a
        # valid convolution no longer has a complete receptive field.
        start = min(self.start, prob.shape[-1] - 4 * self.block)
        band = prob[:, :, start : start + 4 * self.block]
        # An adjacent object can light up one block. Continuation requires
        # support along the entire path within a single candidate orientation.
        support = band.reshape(len(poses), len(lines), 4, self.block).mean(3).min(2)
        best = (support + core * 0.25).argmax(0)
        return support[best, np.arange(len(lines))]


class ExtentNet(nn.Module):
    """Learn which longitudinal samples still belong to an aligned object."""

    def __init__(self):
        super().__init__()
        self.pose = None
        self.segment = nn.Sequential(
            nn.Conv1d(5, 24, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(24, 16, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(16, 1, 1),
        )

    def forward(self, x):
        return self.segment(x).squeeze(1)

    @staticmethod
    def features(crops):
        x = np.float32(crops) / 255
        margin = round(x.shape[1] * 0.23)
        y = x[:, margin:-margin]
        d = np.abs(np.diff(y, axis=2, prepend=y[:, :, :1]))
        return torch.from_numpy(
            np.stack(
                [y.mean(1), y.std(1), d.mean(1), y.max(1), x[:, [1, -2]].mean(1)], 1
            )
        )

    @classmethod
    def fit(cls, rows, lengths, seed):
        # Trust provisional matches only where the modal inventory recurs.
        samples = [row for row in rows if row is not None]
        if len(samples) < 0.9 * len(rows) or not samples:
            return None
        types = np.array([v[0][:, 1] for v in samples]).astype(int)
        codes = np.eye(len(lengths))[types]
        counts = codes.sum(1)
        expected = np.median(counts, 0)
        valid = (counts == expected).all(1)
        if valid.mean() < 0.85 or expected.min() < 1:
            return None
        obs = np.stack([v[1] for v in samples])[valid]
        torch.manual_seed(seed)
        net = cls()
        x = cls.features(np.concatenate(obs))
        net.lengths = np.asarray(lengths)
        target = torch.tensor(
            np.arange(x.shape[-1])[None] < net.lengths[types[valid].flatten(), None],
            dtype=torch.float32,
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.007)
        for _ in range(250):
            idx = torch.randint(len(x), (64,))
            pred = net(x[idx])
            loss = nn.functional.binary_cross_entropy_with_logits(pred, target[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.period = PeriodNet.fit(np.concatenate(obs), seed)
        net.expected = expected
        # Arrange each pair by its provisional class for balanced sampling.
        order = types[valid].argsort(1)
        # Sample one representative per type, even if a type occurs repeatedly.
        paired = obs[np.arange(len(obs))[:, None], order[:, [0, -1]]]
        net.continuation = ContinuationNet.fit(paired, net.lengths, seed)
        # Remove information from candidate ranking by permuting the slots.
        arrangements = permuted_context(codes[valid], seed)
        sources = np.tile(np.flatnonzero(valid), len(arrangements) // valid.sum())
        net.context = ContextNet.fit(arrangements, seed, groups=sources)
        net.completion = CompletionNet.fit(list(arrangements.transpose(1, 0, 2)), seed)
        return net.eval()

    @torch.no_grad()
    def measure(self, crops):
        y = self(self.features(crops)).sigmoid().numpy()
        lo, hi = np.sort(self.lengths).astype(int)
        margin = max(1, round((hi - lo) * 0.08))
        extension = y[:, lo + margin : hi - margin].mean(1)
        core = y[:, round(0.73 * lo) : lo - margin].mean(1)
        ends = []
        for profile in y:
            window = max(2, round(lo * 0.09))
            avg = np.convolve(profile, np.ones(window) / window, "valid")
            base = round(lo * 0.45)
            low = np.flatnonzero(avg[base:] < 0.4)
            ends.append(base + window // 2 + low[0] if len(low) else len(profile))
        return extension, core, np.array(ends)

    def calibrate(self, rows, extras=()):
        valid = [row for row in rows if row is not None]
        self.confidence = min(lines[:, 0].min() for lines, _ in valid) * 0.93

        self.extra_limit = max(
            (
                self.period.weakest(crops)
                for lines, crops in extras
                if lines[:, 0].min() >= self.confidence
            ),
            default=0.0,
        )

    def surplus(self, im, lines, r, templates, score):
        if (
            len(lines) <= self.expected.sum()
            or min(row[0] for row in lines) < self.confidence
        ):
            return False
        lines = np.asarray(lines)
        if self.period.weakest(strips(im, lines, r)) <= max(0, self.extra_limit):
            return False
        evidence = self.continuation.evidence(im, lines, r)
        types = np.argsort(self.lengths)[(evidence > 0.5).astype(int)]
        counts = np.bincount(types, minlength=len(self.expected))
        if (counts < self.expected).any():
            return False
        # A surplus among interchangeable instances implicates each copy.
        for line, k in zip(lines, types):
            if counts[k] > self.expected[k]:
                score[footprint(templates[k], line, r, im.shape)] = 0.95
        return bool(score.any())

    @torch.no_grad()
    def localize(self, im, lines, r, score):
        if (
            len(lines) != self.expected.sum()
            or min(row[0] for row in lines) < self.confidence
        ):
            return False
        lines = np.asarray(lines)
        _, t, ends = self.measure(strips(im, lines, r))
        lo = self.lengths.min()
        short = ends < lo * 0.84
        if np.any(t[short] > 0.5):
            return False
        # A neighboring component can look like a continuation of the
        # intact part. Use the same learned continuation test in both cases.
        evidence = self.continuation.evidence(im, lines, r)
        types = np.argsort(self.lengths)[(evidence > 0.5).astype(int)]
        codes = np.eye(len(self.lengths))[types]
        if not short.any() and self.context.deviations(codes[None]).max() <= 1:
            return False
        # A truncated instance does not identify its original length.
        # Complete from each intact observation and retain tied explanations.
        alternatives = self.completion.alternatives(codes, visible=~short)
        options = self.lengths[alternatives.reshape(-1, *codes.shape).argmax(2)]
        # Only change the projection after the inventory decision. Refining
        # a pose must not change the evidence for the original mismatch.
        width = 0.55
        if self.pose is not None:
            lines = self.pose.refine(im, lines, r)
            if self.pose.half_width is not None:
                width = self.pose.half_width
        for j, line in enumerate(lines):
            if short.any() and not short[j]:
                continue
            observed = ends[j] if short[j] else self.lengths[types[j]]
            u = line[4:] - line[2:4]
            u = u / np.linalg.norm(u)
            normal = u[::-1] * [-1, 1]
            for expected in np.unique(options[:, j]):
                if abs(observed - expected) < 0.15 * lo:
                    continue
                corners = [
                    line[2:4]
                    + r / 10
                    + r * (u * z / SAMPLES_PER_RADIUS + normal * side)
                    for z, side in [
                        (observed, -width),
                        (observed, width),
                        (expected, width),
                        (expected, -width),
                    ]
                ]
                cv.fillConvexPoly(score, np.rint(corners).astype("i"), 0.95)
        return bool((score > 0.8).any())
