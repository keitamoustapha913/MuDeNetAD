"""Repeat the length audit with whole-profile or paired endpoint scoring."""

import sys

from .extent_sets_check import run

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("profile", "tips"):
        raise SystemExit("Supply profile or tips followed by all five dataset roots")
    run(sys.argv.pop(1))
