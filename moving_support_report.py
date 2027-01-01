from moving_modes_report import baseline, load, summary, update
from moving_support import METHODS
from moving_support_check import archive


def compare(original, data, seed):
    limits, scores = data
    key = "pair" + str(seed)
    if {k for k, v in original.items() if key in v} != set(scores):
        raise ValueError("Different proposal coverage")
    base = baseline(seed)
    for i, name in enumerate(METHODS):
        rows = {k: {} for k in original}
        for k, bits in scores.items():
            raw = original[k][key][0] > limits["raw"]
            if bool(bits & 1) != raw:
                raise ValueError("Raw decisions differ")
            if bits & (1 << i):
                rows[k][name] = original[k][key][1]
        revised, alarms = update(base, rows, name)
        if alarms:
            raise ValueError("Calibration mismatch")
        yield name, summary(revised)


if __name__ == "__main__":
    original = archive()
    for seed, values in load("moving_support_results.txt").items():
        for name, result in compare(original, values, int(seed)):
            print(seed, name, result)
