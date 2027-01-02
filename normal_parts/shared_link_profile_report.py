"""Evaluate predictions of hidden link cross sections."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_contacts import Contacts
from .shared_hidden_end import Completion
from .shared_link_profile import Profiles
from .shared_link_tips import TipStudy
from .shared_link_trace import Links
from .shared_pair_selection import Surplus
from .shared_part_rows import Rows
from .shared_part_split import Splits
from .shared_texture_body import Body
from .shared_thick_parts_report import evaluate

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        for line in evaluate(
            root,
            Completion,
            Body,
            Rows,
            Links,
            Contacts,
            Surplus,
            (Splits, TipStudy, Profiles),
        ):
            print(line, flush=True)
