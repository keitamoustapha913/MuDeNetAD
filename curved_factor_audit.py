"""Check the crossed runs against the original matched-seed surface study."""

import json
import sys
from pathlib import Path


def summarize(rows, reference):
    p, seeds, n, (limits, healthy, photos) = reference
    runs = {(r[1], r[2]) for r in rows}
    if len(rows) != 4 or runs != {(i, j) for i in seeds[:2] for j in seeds[:2]}:
        raise ValueError("Missing or repeated factor combination")
    for product, edit, net, count, thresholds, highest, changes in rows:
        if (
            product != p
            or count != n
            or len(thresholds) != 2
            or not photos.keys() <= changes.keys()
        ):
            raise ValueError("Incomplete fit")
        limit = max(thresholds)
        if edit == net:
            i = seeds.index(net)
            if (
                limit != limits[i]
                or highest / limit != healthy[i]
                or changes.keys() != photos.keys()
            ):
                raise ValueError("Control calibration mismatch")
            for key, (ratios, counts) in photos.items():
                response, triple = changes[key]
                if response / limit != ratios[i] or triple != counts[i]:
                    raise ValueError("Control output mismatch")
        for key, (value, (actual, hit, area)) in changes.items():
            if not 0 <= hit <= min(actual, area) or (value > limit) != (area > 0):
                raise ValueError("Invalid prediction")
            if key in photos and actual != photos[key][1][0][0]:
                raise ValueError("Changed annotation")
        yield [
            edit,
            net,
            *thresholds,
            highest,
            [(k, v, counts) for k, (v, counts) in changes.items() if counts[2]],
        ]


if __name__ == "__main__":
    ref = json.loads(Path("curved_pool_31.txt").read_text().splitlines()[0])
    rows = list(map(json.loads, Path(sys.argv[1]).read_text().splitlines()))
    for result in summarize(rows, ref):
        print(json.dumps(result, allow_nan=False))
