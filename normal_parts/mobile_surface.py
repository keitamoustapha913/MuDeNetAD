"""Learn the appearance of damaged or rescaled mobile components from normal views."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .discontinuity import SurfaceNet
from .mobile_profile import MobileProfile
from .mobile_scale import MobileScale
from .mobile_texture import MobileTexture
from .surface import Surface


def thumbnail(im):
    return cv.resize(im, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)


def crops(images, points, r):
    out = []
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    for im, row in zip(images, points, strict=True):
        for p in row[:-1, :2]:
            tile = cv.getRectSubPix(
                im, (2 * r + 1, 2 * r + 1), tuple(np.float32(p * 0.5))
            )
            g = cv.cvtColor(tile, cv.COLOR_BGR2GRAY)
            support = np.uint8((g > 105) & (np.hypot(y, x) < r * 0.95))
            support = cv.morphologyEx(support, cv.MORPH_CLOSE, np.ones((3, 3), "uint8"))
            if 0.18 < support.mean() < 0.55:
                out.append((tile, support))
    return out


def synth(im, c, mode, rng):
    """Paste a scaled part or corrupt a local patch and return its support."""
    n = im.shape[0]
    y, x = rng.integers(n // 4, n * 3 // 4, size=2)
    a = np.zeros((n, n), "f")
    if mode == 0:
        return im, a
    if mode in [1, 2, 3]:
        tile, m = c[rng.integers(len(c))]
        scale = rng.uniform(1.35, 2.9) if mode != 1 else rng.uniform(0.35, 0.8)
        mat = cv.getRotationMatrix2D(
            tuple([len(m) // 2] * 2), rng.uniform(0, 360), scale
        )
        mat[:, 2] += [x - len(m) // 2, y - len(m) // 2]
        a = cv.warpAffine(m.astype("f"), mat, (n, n))
        source = cv.warpAffine(tile, mat, (n, n)).astype("f") * rng.uniform(0.45, 1.15)
    else:
        radius = rng.integers(3, 25)
        cv.ellipse(
            a,
            (int(x), int(y)),
            (int(radius), int(rng.integers(2, radius + 1))),
            rng.uniform(0, 180),
            0,
            360,
            1,
            -1,
        )
        if mode == 4:
            source = rng.uniform(0, 255, 3)
        elif mode == 5:
            source = rng.uniform(0, 16)
        else:
            source = im[::-1].astype("f") * rng.uniform(0.5, 1.4)
    a = cv.GaussianBlur(a, (3, 3), 0.55)
    alpha = a[..., None] * rng.uniform(0.8, 1.0)
    return np.uint8(np.clip(im * (1 - alpha) + source * alpha, 0, 255)), a


def train_scene(images, pts, radius, seed, steps=950):
    """Condition a four-channel segmenter on the median normal background."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ims = np.stack([thumbnail(im) for im in images])
    c = crops(ims, pts, round(0.9 * radius))
    if not c or min(ims.shape[1:3]) <= 80:
        return None
    model = SurfaceNet(4).to(memory_format=torch.channels_last)
    med = np.median(ims[::5], axis=0).astype("uint8")
    gray = cv.cvtColor(med, cv.COLOR_BGR2GRAY)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    n = 80
    for step in range(steps):
        if step == int(0.8 * steps):
            opt.param_groups[0]["lr"] = 0.0008
        data = np.empty((16, n, n, 4), "uint8")
        labels = np.empty((16, n, n), "f")
        for i, (j, y, x) in enumerate(
            rng.integers([len(ims), ims.shape[1] - n, ims.shape[2] - n], size=(16, 3))
        ):
            data[i, :, :, :3], labels[i] = synth(
                ims[j, y : y + n, x : x + n], c, i % 8, rng
            )
            data[i, :, :, 3] = gray[y : y + n, x : x + n]
        pred = model(torch.from_numpy(data))
        loss = F.binary_cross_entropy_with_logits(
            pred,
            F.avg_pool2d(torch.from_numpy(labels), 2),
            pos_weight=torch.tensor(5.0),
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    return model.eval(), gray


def localcrop(im, p, r):
    return cv.getRectSubPix(im, (2 * r, 2 * r), tuple(np.float32(p[:2])))


def diskdata(ims, pts, r=32):
    return np.stack(
        [
            localcrop(im, p, r)
            for im, row in zip(ims, pts, strict=True)
            for p in row[:-1]
        ]
    )


def train_local(ims, pts, seed, steps=550):
    """Learn which pixels of a typical part were erased or filled."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SurfaceNet().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    data = diskdata(ims, pts)
    gray = np.stack([cv.cvtColor(p, cv.COLOR_BGR2GRAY) for p in data])
    y, x = np.mgrid[-32:32, -32:32]
    typical = np.median(gray, 0) > 100

    for step in range(steps):
        if step == int(0.8 * steps):
            opt.param_groups[0]["lr"] = 0.0008
        idx = rng.integers(len(data), size=16)
        batch = data[idx].copy()
        target = np.zeros((len(idx), 64, 64), "f")
        for i, j in enumerate(idx):
            if i % 4 == 0:
                continue
            if i % 4 in [1, 2]:
                angle = rng.uniform(-np.pi, np.pi)
                z = (x * np.cos(angle) + y * np.sin(angle) > rng.uniform(-4, 20)) & (
                    np.hypot(x, y) < 27
                )
                shade = rng.uniform(21, 84)
                patch = shade + rng.normal(0, 2, (64, 64, 1)) + rng.uniform(-9, 9, 3)
                target[i] = z & ((gray[j] > 100) | typical)
            else:
                dx, dy = rng.uniform(-6, 6, 2)
                z = np.hypot(x - dx, y - dy) < rng.uniform(8, 15)
                patch = np.roll(data[rng.integers(len(data))], 18, axis=0)
                target[i] = z
            a = cv.GaussianBlur(z.astype("f"), (3, 3), 0.75)[..., None]
            batch[i] = batch[i] * (1 - a) + patch * a
            dx, dy = rng.integers(-5, 6, 2)
            batch[i] = np.roll(batch[i], (dx, dy), axis=(0, 1))
            target[i] = np.roll(target[i], (dx, dy), axis=(0, 1))
        pred = model(torch.from_numpy(batch))
        loss = F.binary_cross_entropy_with_logits(
            pred,
            F.avg_pool2d(torch.from_numpy(target), 2),
            pos_weight=torch.tensor(3.0),
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def raw(model, im, p):
    rows = np.stack([localcrop(im, t, 32) for t in p])
    return model(torch.from_numpy(rows)).numpy()


def project(local, center, shape):
    h, w = local.shape
    x, y = np.rint(center[:2]).astype(int)
    shift = np.float32([[1, 0, x - w // 2], [0, 1, y - h // 2]])
    return cv.warpAffine(np.float32(local), shift, shape[::-1]) > 0.5


class MobileSurface:
    """Compare local part predictions and scene evidence against normal validation."""

    texture = scale = finish = profile = None
    local_finish_limit = None
    recheck_boundary = True
    check_scale_views = False

    @classmethod
    def learn(cls, mobile, train, validation, seed, radius=None):
        self = cls()
        self.mobile = mobile
        self.appearance = Surface(train)
        self.radius = mobile.radius
        points = np.stack([mobile.locate(im) for im in train])
        self.local = train_local(train, points, seed)
        result = train_scene(train, points, self.radius, seed)
        if result is None:
            return None
        self.scene, self.gray = result
        if radius is not None:
            self.texture = MobileTexture.learn(
                mobile, train, points, validation, radius, seed
            )
            if self.texture is not None:
                self.finish = self.texture.finish
                self.profile = MobileProfile.learn(
                    mobile.region, train, validation, seed
                )
        self.scale = MobileScale.learn(mobile, validation)
        local, scene, flux = [], [], []
        for im in validation:
            peaks = mobile.locate(im)[:-1]
            local.append(self.strength(raw(self.local, im, peaks)).max())
            scene.append(self.scene_score(im)[1].max())
            flux.extend(self.flux(im, peaks))
        self.local_limit = max(1.0, max(local))
        self.scene_limit = max(0.0, max(scene))
        self.flux_limit = max(flux) + 2 * np.std(flux)
        return self

    def flux(self, im, peaks):
        return np.array(
            [localcrop(im, p, max(1, int(self.radius / 2))).mean() for p in peaks]
        )

    def scene_score(self, im):
        values = self.scene.raw(np.dstack([thumbnail(im), self.gray]))
        return values, cv.blur(values, (7, 7))

    @staticmethod
    def strength(values):
        return np.maximum(values, 0).sum((1, 2))

    def filled(self, im, peaks):
        # If a compact center is obscured, consider the spare proposal too.
        # A landmark from the original point family already explains a bright peak.
        candidates = peaks[self.flux(im, peaks) > self.flux_limit]
        if not len(candidates):
            return None
        primary, _ = self.mobile.landmarks.locate(im)
        for x, y, _ in candidates:
            if not self.mobile.region[int(y), int(x)]:
                continue
            if np.linalg.norm(primary[:-1] - [x, y], axis=1).min() < self.radius:
                continue
            mask = np.zeros(im.shape[:2], "uint8")
            cv.circle(mask, (round(x), round(y)), round(0.75 * self.radius), 1, -1)
            return mask > 0
        return None

    def predict(self, im, event, *, neural=True):
        result = self.damage(im, event, neural=neural)
        if (
            neural
            and self.check_scale_views
            and self.scale is not None
            and (
                (event == "type_shortage" and result is None)
                or (result is not None and result[1] == "filled_center")
            )
        ):
            enlarged = self.scale.consensus(im, self.mobile)
            if enlarged is not None:
                return enlarged, "enlarged_component"
        if (
            neural
            and self.scale is not None
            and result is not None
            and result[1] in ("boundary", "scene_damage", "unexplained_detail")
        ):
            ring = self.scale.refine(im, self.mobile.locate(im)[:-1])
            # A large part can look like a breach of the enclosing boundary.
            # Check its scale even when the predicted type counts are correct.
            if (
                ring is None
                and self.check_scale_views
                and self.recheck_boundary
                and result[1] == "boundary"
            ):
                ring = self.scale.consensus(im, self.mobile)
            if ring is not None:
                return ring, "enlarged_component"
        if (
            neural
            and self.finish is not None
            and self.local_finish_limit is not None
            and event == "none"
            and result is not None
            and result[1] == "local_damage"
        ):
            # Replacing a specific alert requires stronger evidence than
            # refining an unexplained region.
            score, mask = self.finish.score(im)
            if score > self.local_finish_limit and mask.any():
                return mask, "changed_finish"
        if (
            neural
            and self.finish is not None
            and event == "none"
            and result is not None
            and result[1] in ("scene_damage", "unexplained_detail")
        ):
            patch = self.finish.refine(im)
            # A patch inside the current alert corroborates its location.
            # Only move the alert when the two predictions disagree.
            if patch is not None and not np.any(patch & result[0]):
                return patch, "changed_finish"
        if (
            neural
            and self.profile is not None
            and event == "none"
            and (result is None or result[1] in ("scene_damage", "unexplained_detail"))
        ):
            profile = self.profile.predict(im)
            if profile is not None:
                if result is not None and np.any(profile & result[0]):
                    profile = profile | result[0]
                return profile, "unusual_profile"
        return result

    def damage(self, im, event, *, neural=True):
        color = self.appearance.unexpected_color(im)
        if color.any():
            return color, "unusual_color"
        # A confident type shortage already accounts for all compact centers.
        # A bright spare proposal cannot explain a wrong inventory mix.
        if event == "type_shortage":
            return None
        peaks = self.mobile.locate(im)
        # A weak spare can be useful when a real center was obscured. When
        # every expected center is strong, it is a background proposal.
        complete = (
            neural
            and self.check_scale_views
            and peaks[-2, 2] >= self.mobile.ceiling
            and peaks[-1, 2] <= self.mobile.floor
        )
        filled = self.filled(im, peaks[:-1] if complete else peaks)
        if filled is not None:
            return filled, "filled_center"
        if event in ("missing", "missing_other", "extra", "unfamiliar_part"):
            return None
        intrusion = self.appearance.intrusion(cv.cvtColor(im, cv.COLOR_BGR2GRAY))
        if intrusion.any():
            return intrusion, "boundary"
        if not neural:
            return None
        values, energy = self.scene_score(im)
        high = energy > self.scene_limit
        if high.any():
            # Only retain positive regions attached to a strong response.
            _, labels = cv.connectedComponents(np.uint8(values > 0.5))
            keep = np.unique(labels[high])
            keep = keep[keep != 0]
            if len(keep):
                out = (
                    cv.resize(np.float32(np.isin(labels, keep)), im.shape[1::-1]) > 0.5
                )
                return out, "scene_damage"
        if self.texture is not None and event == "none":
            extra = self.texture.predict(im, peaks[:-1])
            if extra is not None:
                return extra, "unexplained_detail"
        scores = raw(self.local, im, peaks[:-1])
        energy = self.strength(scores)
        best = energy.argmax()
        if energy[best] > self.local_limit and peaks[best, 2] >= self.mobile.floor:
            local = cv.resize(scores[best], (64, 64)) > 0
            return project(local, peaks[best], im.shape[:2]), "local_damage"
        return None
