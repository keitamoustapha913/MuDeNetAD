"""Normal colour envelope and intrusion of the surrounding background."""

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt


def color_bins(im):
    b, g, r = cv.split(cv.blur(im, (7, 7)).astype("f"))
    chroma = np.int32(np.clip(np.stack([g - b, r - g], 0) + 128, 0, 255))
    return (np.int32(g / 8), *tuple(chroma))


class Surface:
    def __init__(self, images):
        occupied = np.zeros((32, 256, 256), bool)
        edges = []
        warm = []
        for im in images[:: max(1, len(images) // 120)]:
            occupied[color_bins(im)] = True
            b, _, red = cv.split(cv.blur(im.astype("f"), (7, 7)))
            warm.append((red - b).max())
            gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            edges.append(np.r_[gray[0], gray[-1], gray[:, 0], gray[:, -1]])
        self.distance = distance_transform_edt(~occupied, sampling=[4, 1, 1]).astype(
            "f"
        )
        self.warm_limit = float(np.percentile(warm, 99) * 1.15)
        self.background = float(np.percentile(edges, 98) + 3)

    def unexpected_color(self, image):
        gap = cv.blur(self.distance[color_bins(image)], (9, 9))
        n, label, _, _ = cv.connectedComponentsWithStats(np.uint8(gap > 2.5))
        valid = np.bincount(label[gap > 6], minlength=n) > 10
        valid[0] = False
        region = valid[label]
        if not region.any():
            return region
        if gap.max() > 30 and region.sum() < 2000:
            return region & (gap > gap.max() * 0.12)
        if region.sum() > 3000:
            # A large foreign surface may have achromatic specular highlights.
            points = cv.findNonZero(np.uint8(region))
            hull = cv.convexHull(points)
            if cv.contourArea(hull) < 1.65 * region.sum():
                filled = cv.fillConvexPoly(np.uint8(region), hull, 1)
                return cv.dilate(filled, np.ones((7, 7), "uint8")) > 0
        if gap.max() < 15:
            return cv.dilate(np.uint8(region), np.ones((5, 5), "uint8")) > 0
        return region

    def intrusion(self, im):
        """Fit each outer edge independently so damage cannot move a corner."""

        contours = cv.findContours(
            np.uint8(cv.medianBlur(im, 5) > self.background + 2),
            cv.RETR_EXTERNAL,
            cv.CHAIN_APPROX_NONE,
        )[0]
        if not contours:
            return np.zeros_like(im, bool)
        c = max(contours, key=cv.contourArea)
        corners = cv.boxPoints(cv.minAreaRect(c))
        out = []
        for p, q in zip(corners, np.roll(corners, -1, axis=0)):
            u = q - p
            w = np.linalg.norm(u)
            if w < 10:
                return np.zeros_like(im, bool)
            u /= w
            n = np.array([-u[1], u[0]])
            a = c[:, 0] - p
            x = a @ u
            y = a @ n
            valid = (x > 0.06 * w) & (x < 0.94 * w) & (abs(y) < 26)
            if valid.sum() < 10:
                return np.zeros_like(im, bool)
            vx, vy, x0, y0 = cv.fitLine(c[valid], cv.DIST_HUBER, 0, 0.01, 0.01).ravel()
            out.append([vy, -vx, vx * y0 - vy * x0])
        x = np.cross(out, np.roll(out, -1, axis=0))
        if (abs(x[:, 2]) < 0.2).any():
            return np.zeros_like(im, bool)
        pts = np.rint(x[:, :2] / x[:, 2:]).astype(np.int32)
        support = cv.fillConvexPoly(np.zeros_like(im), pts, 1)
        dark = np.uint8(
            (im < self.background - 1)
            & (cv.erode(support, np.ones((7, 7), "uint8")) > 0)
        )
        dark = cv.morphologyEx(dark, cv.MORPH_OPEN, np.ones((3, 3), "uint8"))
        count, lab = cv.connectedComponents(dark)
        width = np.bincount(
            lab[cv.erode(dark, cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))) > 0],
            minlength=count,
        )
        valid = width > 30
        valid[0] = False
        core = valid[lab]
        if not core.any():
            return core
        # Recover shallow portions contiguous with a confirmed intrusion.
        grow = np.uint8(
            (im < self.background + 1)
            & (cv.erode(support, np.ones((7, 7), "uint8")) > 0)
        )
        _, parts = cv.connectedComponents(
            cv.morphologyEx(grow, cv.MORPH_OPEN, np.ones((3, 3), "uint8"))
        )
        labels = np.unique(parts[core])
        return (
            cv.dilate(
                np.uint8(np.isin(parts, labels[labels > 0])), np.ones((9, 9), "uint8")
            )
            > 0
        )


def surrounding_damage(im, intrusion, area, disks, lines, r):
    """Grow a gap along connected rough edges away from parts and seals."""
    valid = cv.erode(area, np.ones((r, r), "uint8"))
    for _, x, y in disks:
        cv.circle(valid, (int(x), int(y)), round(1.14 * r), 0, -1)
    for line in lines:
        a, b = np.int32(line[2:].reshape(2, 2) + r / 10)
        cv.line(valid, a, b, 0, round(1.7 * r))
        cv.circle(valid, np.int32(0.88 * a + 0.12 * b), round(1.25 * r), 0, -1)
    diff = cv.absdiff(im, cv.GaussianBlur(im, (9, 9), 2))
    texture = cv.blur(np.float32((valid > 0) & (diff > 8) & (im < 150)), (13, 13))
    count, labels = cv.connectedComponents(np.uint8(texture > 0.27))
    overlap = np.bincount(labels[intrusion], minlength=count)
    overlap[0] = 0
    inner = cv.erode(area, np.ones((3 * r, 3 * r), "uint8"))
    return intrusion | ((overlap[labels] > 0.16 * r * r) & (inner > 0))
