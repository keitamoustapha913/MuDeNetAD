# Learn where to search for smooth elongated objects

After [radial correction](RADIAL_PROFILE.md), one inspector marked only 2,037 of 5,876 pixels on screw bag 062. The warning stopped partway along a long reflective shaft. The other fit reached 4,801 pixels. The two errors have different sizes but both predictions leave part of the same continuous surface uncovered.

## Search area

We reused the [earlier neural profile classifier](normal_parts/mobile_profile.py). It learns to distinguish observed normal line measurements from synthetic longer and smoother versions. Two parallel edges need to agree. The largest response in normal validation photographs sets a lower limit on the score, with a floor at zero.

Applied over the full frame, the method often found packaging seams. We instead measure grayscale variation across good training images, smooth the variation map and keep the largest connected region above the 65th percentile of the original variation. The network learns from lines in that region. The percentile and smoothing rule are engineered. No product coordinates enter the fit.

| Network start | Good bags with raw proposals across the frame | Inside the learned region |
|---|---:|---:|
| 42 | 2 | 0 |
| 7 | 19 | 0 |
| 13 | 13 | 0 |
| 31 | 9 | 0 |

These are separate proposal counts on the same 122 good test bags. The integrated detector retains earlier false alarms.

## How wide should the warning be?

We require an overlapping earlier warning and protect inventory decisions. We estimate the long axis of the detected bright strip and take the median brightness along it at each perpendicular offset. We extend toward the background on both sides, stopping at 1% of the contrast above the estimated floor. If either side reaches the search limit we keep the earlier warning. The original bright strip must account for at least half the newly included pixels.

| Decision | Structural Dice at 42 | Structural Dice at 7 |
|---|---:|---:|
| Incoming | 81.42% | 82.90% |
| Add bright strip alone | 82.28% | 83.02% |
| Extend every overlapping strip | 82.22% | 82.65% |
| Require a gap along the length | 82.70% | 82.90% |
| Require support for half the added area | 82.70% | 83.12% |

The gap control divides the strip into 16 sections. Eleven consecutive sections lacked overlap at start 42. Every section had some overlap at start 7. The support rule also prevents a large sideways expansion on 064. We evaluated five brightness fractions and selected the rule after benchmark inspection.

All four classifier starts gave the same selected counts on each set of incoming masks. Only 062 changed. The new predictions covered 5,234 of 6,975 proposed pixels and 5,424 of 6,734 respectively. Mean structural Dice reached 73.67% and 76.69%. The paired bootstrap intervals for pooled improvement were 0 to 4.11 and 0 to 0.70 percentage points. Neither run recovered a complete miss. A single shared example is weak evidence of generalization.

## Reproduction

Use the verified [edge cache](EDGE_BAND.md) for proposal experiments. No line proposal in the learned region occurred on an image changed by radial correction. The replay checks agreement of prior counts on every proposed image. Fresh evaluation uses the integrated model with both stages.

```sh
python -m normal_parts.variable_lines_check ROOT EDGE_CACHE WHOLE.xz --whole
python -m normal_parts.variable_lines_check ROOT EDGE_CACHE VARIABLE.xz
python -m normal_parts.line_width_check ROOT EDGE_CACHE WIDTHS.xz
python -m unittest tests.test_variable_lines
for seed in 42 7; do
    python -m normal_parts.warning_cache ROOT "$seed" "FINAL/$seed.bin.xz" --variable-lines
done
python -m normal_parts.line_progress --verify ROOT FINAL
```

The three archives are normal_parts_lines_whole.json.xz, normal_parts_lines_variable.json.xz and normal_parts_line_gaps.json.xz respectively. Use fresh output paths. The width check refits the models and verifies their selected ridge counts against the archived variable-region proposals.

## Full retraining

We retrained the complete inspector including the radial and line stages. Reloading all 341 packed predictions per start matched every expected count of annotated, overlapping and predicted pixels. Logical Dice stayed at 96.60% and 96.32%. Combined Dice reached 96.33% and 96.08%. Structural Dice reached 82.70% and 83.12%. The detector still missed 8 and 4 of 82 damaged bags completely and flagged 5 and 6 good bags. The [five-product comparison](FIVE_PRODUCT_PROGRESS.md) retains earlier results on the four unchanged paths.
