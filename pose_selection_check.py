"""Fit window selection and test it without any category-specific settings."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from pose_selection import Pose
from relative_pose_check import collect
from shared_registration_check import metrics


def check(root):
    reference, pairs, delta, test, shifts = collect(root)
    pose = Pose.fit(reference, pairs, delta)
    found = np.stack([[pose.from_profiles(v) for v in sample] for sample in test])
    scores = [metrics(found[:, j], shifts[j]) for j in [[0, 1, 2], [0, 3, 4]]]
    return {
        "axes": [[a.radius, a.channel, a.origin] for a in pose.axes],
        "scores": scores,
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    for root in map(Path, sys.argv[1:]):
        print(root.name, json.dumps(check(root)), flush=True)
