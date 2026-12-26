# How much does localization vary with training initialization?

Individual fits sometimes flag different good bags. We recorded each pixel's four predictions jointly, separating marked and unmarked pixels. This lets us measure every three-fit majority and every four-fit threshold without choosing a model per photograph. The runs use identical training and test images. The first experiment uses the [line detector](VARIABLE_LINES.md) before the adjacent pattern correction.

| Start or minimum votes | Logical Dice | Combined Dice | Structural Dice | Structural mean | Structural misses | Good alarms |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 96.60% | 96.33% | 82.70% | 73.67% | 8 | 5 |
| 7 | 96.32% | 96.08% | 83.12% | 76.69% | 4 | 6 |
| 13 | 95.64% | 95.32% | 78.34% | 70.64% | 9 | 8 |
| 31 | 85.99% | 85.78% | 72.16% | 64.32% | 15 | 12 |
| 1 of 4 | 96.30% | 95.88% | 72.23% | 73.23% | 2 | 19 |
| 2 of 4 | 96.67% | 96.43% | 84.01% | 76.02% | 5 | 5 |
| 3 of 4 | 96.45% | 96.19% | 83.52% | 72.27% | 9 | 3 |
| 4 of 4 | 84.82% | 84.69% | 77.85% | 60.40% | 20 | 3 |

The four possible three-fit majorities reached 83.32–84.60% structural Dice. Requiring agreement reduced the influence of unstable alarms but suppressed some real warnings. For example, on damaged bag 076 only two inspectors agreed on the defect. Requiring a third vote lost it.

## Order matters

We tried the [adjacent pattern check](PAIRED_DETAIL.md) after voting without each fit's separate inventory decision. With two votes required, 068 gained 2,017 correctly identified pixels. On 045 and 056 the extra regions included only 19 correct pixels out of 2,437. The adjustment also expanded three logical warnings. Structural Dice fell to 83.95%. With three votes it reached 83.59% but four logical warnings expanded. We excluded this ordering. The next comparison applies the inventory protection inside each complete fit before combining decisions.

## Reproduction

Use separate caches for the two main starts and the additional starts. Generate each file with `python -m normal_parts.warning_cache ROOT SEED CACHE/SEED.bin.xz --variable-lines`. Run `python -m normal_parts.start_votes ROOT MAIN EXTRA` to create the joint archive in a clean output location at the repository root, or omit the arguments to read the tracked archive. Run `python -m normal_parts.voted_detail ROOT MAIN EXTRA` to reproduce the unprotected adjustment with an unused output path for normal_parts_voted_detail.json. The vote archive contains one histogram per image for each truth value, with one bin per binary combination of predictions. The tests compare the histogram calculation with direct pixel votes.
