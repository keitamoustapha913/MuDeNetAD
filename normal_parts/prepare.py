"""Stream LOCO archives into a compact, lossless working copy at evaluation scale."""

import argparse
import io
import tarfile
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image


def prepare(archive, output):
    cv.setNumThreads(1)
    with tarfile.open(archive, "r|xz") as stream:
        for item in stream:
            path = Path(item.name)
            if not item.isfile() or path.suffix != ".png":
                continue
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(path)
            dest = output / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = stream.extractfile(item).read()
            with Image.open(io.BytesIO(data)) as im:
                size = tuple(round(d * 640 / max(im.size)) for d in im.size)
                if "ground_truth" in path.parts:
                    im.convert("L").resize(size, Image.Resampling.NEAREST).save(dest)
                    continue
            image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
            if not cv.imwrite(
                str(dest), cv.resize(image, size, interpolation=cv.INTER_AREA)
            ):
                raise OSError(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.output)
