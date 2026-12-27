"""Align recurring support surfaces to normal templates before finding damage."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .bridge import Bridge
from .constellation import chroma
from .fissure import network, overlap_loss


def regions(b, image):
    im = b.orient(image)
    width = round(min(im.shape[:2]) ** 0.5)
    ker = np.ones((width, width), "B")
    mask = cv.morphologyEx(np.uint8(chroma(im) > b.cut), cv.MORPH_OPEN, ker)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, ker)
    cs = sorted(
        [
            c
            for c in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]
            if cv.contourArea(c) > width**2
        ],
        key=lambda c: cv.boundingRect(c)[0],
    )
    if len(cs) != 2:
        return []
    out = []
    for j, c in enumerate(cs):
        (x, y), (w, h), a = cv.minAreaRect(c)
        if abs(a) > 45:
            a -= np.sign(a) * 90
            w, h = h, w
        angle = np.deg2rad(a)
        u = np.array([np.cos(angle), np.sin(angle)]) * (1 - 2 * j)
        v = np.array([-np.sin(angle), np.cos(angle)])
        h0 = b.heights[np.argmin(abs(b.heights - h))]
        o = np.array([x, y]) - 2 * (width % 2 == 0) + u * (w / 2)
        pad = round(b.width)
        yy, xx = np.mgrid[: round(h0 + 2 * pad), -b.depth - 2 * pad : 2 * pad]
        grid = np.float32(o + u * xx[..., None] + v * (yy[..., None] - len(yy) / 2))
        if b.axis:
            grid = grid[:, :, ::-1].copy()
        out.append((cv.remap(image, grid, None, cv.INTER_LINEAR), grid))
    return out


def register(p, t, cut, search):
    a = np.uint8(chroma(p) > cut) * 255
    chosen = np.eye(2, 3, dtype="f")
    if search:
        y, x = np.nonzero(t > 128)
        if not len(x):
            return chosen
        center = (float(x.mean()), float(y.mean()))
        best = -1
        pad = round(min(t.shape) / 8)
        for angle in range(-40, 41, 5):
            mat = cv.getRotationMatrix2D(center, angle, 1)
            rot = cv.warpAffine(
                a, mat, p.shape[1::-1], flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
            )
            score = cv.matchTemplate(
                cv.copyMakeBorder(rot, pad, pad, pad, pad, cv.BORDER_CONSTANT),
                t,
                cv.TM_CCORR_NORMED,
            )
            _, s, _, loc = cv.minMaxLoc(score)
            if s > best:
                best = s
                mat[:, 2] += mat[:, :2] @ (np.array(loc) - pad)
                chosen = mat.astype("f")
    try:
        _, mat = cv.findTransformECC(
            t, a, chosen.copy(), cv.MOTION_EUCLIDEAN, (3, 30, 0.0001), None, 5
        )
        if np.linalg.norm(mat - chosen) < 12:
            return mat
    except cv.error:
        pass
    return chosen


def templates(b, train):
    bank = [p for im in train for p, g in regions(b, im)][::4]
    out = {}
    for h in sorted({len(p) for p in bank}):
        patches = [p for p in bank if len(p) == h]
        t = np.uint8(np.mean([chroma(p) > b.cut for p in patches], 0) * 255)
        for _ in range(2):
            ps = [
                cv.warpAffine(
                    p,
                    register(p, t, b.cut, False),
                    p.shape[1::-1],
                    flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                )
                for p in patches
            ]
            t = np.uint8(np.mean([chroma(p) > b.cut for p in ps], 0) * 255)
        out[h] = t
    return out


def align(b, ts, image, search=True):
    out = []
    for p, g in regions(b, image):
        if len(p) not in ts:
            continue
        mat = register(p, ts[len(p)], b.cut, search)
        # Compose the two transforms before sampling to avoid blurring fine cracks.
        basis = np.stack([g[0, 1] - g[0, 0], g[1, 0] - g[0, 0]], 1)
        affine = basis @ mat
        affine[:, 2] += g[0, 0]
        patch = cv.warpAffine(
            image, affine, p.shape[1::-1], flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
        )
        out.append((patch, affine))
    return out


def appearance(p):
    return (
        np.stack([chroma(p), cv.cvtColor(p, cv.COLOR_BGR2GRAY)]).astype("f") / 127.5 - 1
    )


def means(pairs):
    return {
        h: np.mean([appearance(p) for p, _ in pairs if len(p) == h], 0)
        for h in {len(p) for p, _ in pairs}
    }


def samples(pairs, refs, seed):
    rng = np.random.default_rng(seed)
    bank = []
    for p, _ in pairs:
        x = np.concatenate([appearance(p), refs[len(p)]])
        for a, b in rng.integers(np.array(p.shape[:2]) - 31, size=(5, 2)):
            bank.append(x[:, a : a + 32, b : b + 32])
    return torch.from_numpy(np.stack(bank))


def practice(x):
    from .fissure import simulate

    _, target = simulate(x)
    n = len(x)
    alpha = target[:, None] * (0.6 + 0.4 * torch.rand(n, 1, 1, 1))
    other = x.flip(0)
    shade = torch.rand(n, 2, 1, 1) * 2 - 1
    shade[:, 0] = torch.rand(n, 1, 1) * 0.4 - 1
    material = torch.where(torch.rand(n, 1, 1, 1) < 0.5, other[:, :2], shade)
    out = x.clone()
    out[:, :2] += alpha * (material - x[:, :2])
    return out, target


def fit(pairs, refs, seed):
    data = samples(pairs, refs, seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = network()
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for step in range(650):
            if step == 550:
                opt.param_groups[0]["lr"] = 0.001
            x = data[torch.randint(len(data), (24,))]
            target = torch.zeros_like(x[:, 0])
            x[8:], target[8:] = practice(x[8:])
            logits = model(x.contiguous(memory_format=torch.channels_last))[:, 0]
            loss = F.binary_cross_entropy_with_logits(logits, target) + overlap_loss(
                logits, target
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()


@torch.no_grad()
def response(net, p, refs):
    x = np.concatenate([appearance(p), refs[len(p)]])
    return net(torch.from_numpy(x[None]))[0, 0].numpy()


def strongest(field):
    _, labels = cv.connectedComponents(np.uint8(field > 0))
    sums = np.bincount(labels.ravel(), weights=field.ravel())
    sums[0] = 0
    j = int(sums.argmax())
    return float(sums[j]), (labels == j) & (j > 0)


def proposals(nets, refs, pairs):
    best = {}
    for p, mat in pairs:
        if len(p) not in refs:
            continue
        f = np.mean([response(net, p, refs) for net in nets], 0)
        contrast = refs[len(p)][0] - appearance(p)[0] - 0.7
        mass, mask = strongest(f)
        value, plain = strongest(contrast)
        for key, score, region in [
            ("mass", mass, mask),
            ("peak", float(f.max()), mask),
            ("contrast", value, plain),
        ]:
            if score > best.get(key, (0,))[0]:
                if key == "peak":
                    _, labels = cv.connectedComponents(np.uint8(f > 0))
                    region = labels == labels.flat[f.argmax()]
                best[key] = (score, region, mat)
    return best


MODES = ("mass", "peak", "contrast")


def scores(opts):
    return [opts.get(k, (0,))[0] for k in MODES]


def calibrate(nets, refs, pairs):
    return np.max([scores(proposals(nets, refs, v)) for v in pairs], axis=0)


def choose(values, limits, mode="both", margin=0.25):
    keys = ("mass", "peak") if mode == "both" else (mode,)
    ratios = {
        k: values[MODES.index(k)] / max(1e-6, limits[MODES.index(k)]) for k in keys
    }
    best = max(keys, key=ratios.get)
    return best if ratios[best] > 1 + margin else None


def project(proposal, shape, pad=0):
    _, region, mat = proposal
    mask = np.uint8(region)
    if pad:
        mask = cv.dilate(mask, np.ones((2 * pad + 1, 2 * pad + 1), "B"))
    return cv.warpAffine(mask, mat, shape[::-1], flags=cv.INTER_NEAREST) > 0


class Inlay:
    @classmethod
    def learn(cls, train, val, seeds, search=True):
        b = Bridge.learn(train, val, seeds[0])
        if b is None:
            return None
        self = cls()
        self.bridge = b
        self.templates = templates(b, train)
        self.search = search
        pairs = [u for im in train for u in self.pairs(im)]
        if not pairs or any(min(p.shape[:2]) < 32 for p, _ in pairs):
            return None
        self.refs = means(pairs)
        self.nets = [fit(pairs, self.refs, s) for s in seeds]
        self.limits = calibrate(self.nets, self.refs, [self.pairs(im) for im in val])
        return self

    def pairs(self, im):
        return align(self.bridge, self.templates, im, self.search)

    def options(self, im):
        return proposals(self.nets, self.refs, self.pairs(im))

    def predict(self, im, prior):
        if prior.any():
            return prior
        opts = self.options(im)
        key = choose(scores(opts), self.limits)
        return prior if key is None else project(opts[key], prior.shape, pad=1)
