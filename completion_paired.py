"""Fit positive and unchanged pairs sharing the same prompt and normal crop."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from completion_net import examples, train
from completion_transfer import run

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    roots = list(map(Path, sys.argv[2:]))
    net = train(examples(roots, "train", seed, 64), seed, healthy_pairs=True)
    run(net, roots, seed)
