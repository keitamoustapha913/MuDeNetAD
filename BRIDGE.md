# Learning which attachment points go together

A wire can reach both ends and still be plugged into the wrong place. The earlier detector could measure how far the assembly extended, but missed 51 and 55 of 108 logical defects entirely. We tested whether examples of correct connections could teach it which positions go together.

The same check ran on five collections. Only connectors consistently showed two widely separated colored ends. In 351 of 360 normal training photos the detector could measure both attachment positions. It grouped the ends by height and learned two, three and five matching position pairs for the three sizes. A small neural classifier learned to predict the expected size group from wire color. The pairing step uses observations from both ends, so it can also learn reversed order in a synthetic test.

The check requires no warnings on the 60 normal validation images before activation. This is a selection condition. The detector still contains explicit assumptions about two ends, a narrow connecting span, color contrast and how to draw each warning. The measurements come from normal photos. The choice of checks was informed by benchmark failures.

## Effect on the standalone detector

| Measurement | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Connector logical Dice | 65.85% → 91.86% | 70.54% → 92.36% |
| Connector mean logical Dice per photo | 26.55% → 75.02% | 26.30% → 74.99% |
| Connector complete logical misses | 51 → 13 | 55 → 13 |
| Connector complete physical misses | 65 → 61 | 71 → 60 |
| Five-product logical Dice | 76.97% → 82.70% | 78.05% → 82.59% |
| Five-product structural Dice | 42.73% → 43.57% | 38.50% → 40.20% |
| Five-product combined Dice | 72.85% → 77.75% | 73.23% → 77.27% |

Enabling only the position warnings recovered 24 complete logical misses at each seed. The full check also handles absent or extra spans, missing ends and incompatible sizes. One good connector photo still triggered an alarm at each seed. There were no additional good-photo alarms.

## Reproduction

Run `python -m normal_parts.bridge_results` from the repository root to replay the saved counts by warning type. To refit, create an empty output directory and run `python -m normal_parts.bridge_check PRODUCT_ROOT OUTPUT_DIR` for each of the five dataset roots. Run `python -m normal_parts.bridge_results OUTPUT_DIR` to rebuild the archive against the [moving-label baseline](MODE_TRACKS.md). A second connector fit produced byte-identical compressed reports at both seeds. This checks repeatability on the same photos. A blind test is still needed.
