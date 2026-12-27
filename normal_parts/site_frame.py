"""Look for a missing boundary between automatically discovered occupied sites."""

import cv2 as cv
import numpy as np

from .constellation import chroma
from .trellis import Trellis, fit_geometry


def profiles(train, val, centers):
    cut = float(
        np.median([cv.threshold(chroma(im), 0, 1, cv.THRESH_OTSU)[0] for im in train])
    )
    geom = fit_geometry(train, centers, cut)
    x = np.stack([geom.scan(im)[0] for im in train])
    v = np.stack([geom.scan(im)[0] for im in val])
    return geom, x, v


def learn(train, val, centers, seed):
    return Trellis.from_profiles(*profiles(train, val, centers), seed)
