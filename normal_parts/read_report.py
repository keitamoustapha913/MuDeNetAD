"""Read fresh JSON reports and their losslessly compressed benchmark copies."""

import json
import lzma


def read_report(path):
    if path.suffix == ".xz":
        with lzma.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))
