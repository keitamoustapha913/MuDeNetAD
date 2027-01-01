"""Learn local and full component changes from registered healthy parts."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .endpoint_surface import patch, transform
from .linked import rectangle

SIDE = 24


def views(image, boxes):
    return (
        torch.from_numpy(
            np.stack(
                [
                    cv.resize(
                        patch(image, b, i), (SIDE, SIDE), interpolation=cv.INTER_AREA
                    )
                    for i, b in enumerate(boxes)
                ]
            )
        )
        .permute(0, 3, 1, 2)
        .float()
        / 255
    )


def synth(x):
    n = len(x)
    axis = torch.linspace(-1, 1, SIDE)
    y, z = torch.meshgrid(axis, axis, indexing="ij")
    a, b, w, h = torch.rand(4, n, 1, 1)
    local = ((y - 1.6 * a + 0.8).abs() < 0.1 + 0.45 * w) & (
        (z - 1.6 * b + 0.8).abs() < 0.1 + 0.45 * h
    )
    edited = x.flip(-1)
    contrast = x.mean((2, 3), keepdim=True) + (x - x.mean((2, 3), keepdim=True)) * 0.15
    edited[::2] = contrast[::2]
    edited[1::4] = x[1::4].mean(1, keepdim=True)
    mask = local.clone()
    mask[: n // 3] = False
    mask[2 * n // 3 :] = True
    return torch.where(mask[:, None], edited, x), mask


class FaceNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 1, 1),
        )

    def forward(self, x):
        return F.interpolate(
            self.body(x), scale_factor=2, mode="bilinear", align_corners=False
        )[:, 0]


@torch.random.fork_rng(devices=[])
def fit(bank, seed):
    torch.manual_seed(seed)
    net = FaceNet()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(500):
        x, mask = synth(bank[torch.randint(len(bank), (48,))])
        logits = net(x + 0.015 * torch.randn_like(x))
        loss = F.binary_cross_entropy_with_logits(logits, mask.float())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def project(field, box, side, shape):
    unit = np.float32([[0, 0], [1, 0], [0, 1]])
    warp = cv.getAffineTransform(unit * (SIDE - 1), transform(box, side, unit))
    return cv.warpAffine(field, warp, shape[::-1])


class Faces:
    def __init__(self, span, train, valid, seed):
        self.span = span

        def crops(im):
            x = np.rot90(im, span.turn)
            return views(x, span.detect(x))

        self.bank = torch.cat([crops(im) for im in train])
        self.net = fit(self.bank, seed)
        self.limit = np.stack([self.fields(crops(im))[0] for im in valid]).max((0, 1))

    @torch.no_grad()
    def fields(self, x):
        prob = self.net(x).sigmoid()
        distance = torch.cdist(x.flatten(1), self.bank.flatten(1))
        nearest = self.bank[distance.argmin(1)]
        diff = (nearest - x).square().mean(1)
        smooth = F.avg_pool2d(diff, 3, 1, 1)
        scores = torch.stack(
            [
                prob.mean((1, 2)),
                diff.mean((1, 2)),
                smooth.amax((1, 2)),
                (prob * smooth).amax((1, 2)),
                diff.flatten(1).median(1).values,
            ],
            1,
        )
        return scores.numpy(), prob.numpy(), smooth.numpy()

    def options(self, image):
        im = np.rot90(image, self.span.turn)
        boxes = self.span.detect(im)
        if len(boxes) != 2:
            return {}
        scores, prob, diff = self.fields(views(im, boxes))
        out = {}
        for i, b in enumerate(boxes):
            ratio = scores[i] / self.limit.clip(1.0e-9)
            if ratio.max() <= 1:
                continue
            support = np.zeros(im.shape[:2], "B")
            rectangle(support, b, 1)
            field = project(diff[i], b, i, support.shape)
            q = project(prob[i], b, i, support.shape)
            for name, active in [
                ("neural", ratio[0] > 1),
                ("nearest", ratio[1] > 1),
                ("joint", min(ratio[:2]) > 1),
                ("peak", ratio[2] > 1),
                ("product", ratio[3] > 1),
                ("median", ratio[4] > 1),
                ("distributed", ratio[1] > 1 and scores[i, 4] > 0.45 * scores[i, 1]),
            ]:
                if not active:
                    continue
                for suffix, mask in [
                    ("full", support > 0),
                    ("local", field > field.max() * 0.25),
                    ("pred", q > 0.5),
                ]:
                    if mask.any():
                        out.setdefault(
                            name + "_" + suffix, np.zeros(image.shape[:2], bool)
                        )[:] |= np.rot90(mask, -self.span.turn)
        return out


def select_face(areas, event, method="adaptive"):
    if event not in ("clear", "conflict"):
        return None
    if method != "adaptive":
        return method if method in areas else None
    if "nearest_full" in areas:
        if "distributed_full" in areas:
            return "distributed_full"
        return "nearest_local"
    if "product_local" in areas and "neural_full" in areas:
        return "product_local"
    return None


class FaceReview:
    """Optional appearance and grayscale checks on the shared span route."""

    def __init__(self, prior, faces=None, bridge=None):
        self.prior = prior
        self.faces = faces
        self.bridge = bridge

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_bridge import Bridge
        from .shared_transfer import TransferReview

        prior = TransferReview.learn(train, valid, seed)
        inspector = prior.prior.base.inspector
        if inspector.route != "span":
            return cls(prior)
        span = inspector.model
        return cls(
            prior,
            Faces(span, train, valid, seed),
            Bridge(span, train, seed, controls=False),
        )

    def predict(self, image):
        from .shared_bridge import visible_link

        if self.faces is None:
            return self.prior.predict(image)
        _, event = self.faces.span.predict(image)
        if event in ("absent", "conflict"):
            link = self.bridge.options(image).get("aug5")
            if link is not None and visible_link(*link[:2]):
                return link[2]
        opts = self.faces.options(image)
        name = select_face({key: m.sum() for key, m in opts.items()}, event)
        return opts[name] if name else self.prior.predict(image)
