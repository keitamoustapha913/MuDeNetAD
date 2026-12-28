# Where should the detector look for a missing part?

After the [moving-part experiment](SITE_INSET.md), the first run had 2.81 million incorrectly included or excluded pixels on logical screw bags. The detector often highlighted the same 117,919 pixels, even though the enclosure moves and some parts remain visible. In two other missing-part cases it highlighted fewer than 2,500 pixels.

## What changed?

The check runs only when the earlier stages discover a mobile inventory and two recurring lengths. Only screw bags qualified in the five collections. The model uses 360 healthy training photos and 60 healthy validation photos.

1. Estimate the background from the image border and fit a rotated rectangle to the largest foreground contour. Require consistent dimensions across training photos. Project component centers into each rectangle. Learn how far each side extends beyond the contents. On this collection the right side had about 105 pixels of unused space after allowing for component radius. No edge coordinates were supplied.
2. Fit the resulting enclosure to each new image. Exclude the detected round parts and the aligned templates of elongated parts found by the neural endpoint detector. This estimates the available space.
3. Train a second neural count check on radial appearance profiles. It favors distinct groups with consistent counts across healthy photos. The two groups each contained two parts on every validation photo for both seeds. The two-way grouping objective is a design choice.
4. Check for remaining texture after excluding compact parts. If the second elongated part is weak and the texture count falls below the healthy validation minimum, consider a missing part. The minimum was 4,021 pixels. Require a negative second detection score before replacing a smaller warning with an enclosure in the final comparison.
5. For a disputed inventory warning, compare each radial profile with healthy examples and check for gaps in its rim. When elongated texture remains unexplained, consider damage near its ends. Protect a whole-region count warning from this endpoint correction if the compact inventory is inconsistent.
6. Measure how often colors occur in a subsample of healthy photos. Where the local rarity exceeds the healthy validation maximum, use the unusual pixels to localize damage. A local color warning can replace an enclosure warning or supplement a smaller prediction.

## Screw-bag results

Pairs give seeds 42 and 7. Pooled Dice includes false positives on healthy images. A complete miss means zero intersection with the annotation.

| Option | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical misses of 137 | Physical misses of 82 |
|---|---:|---:|---:|---:|---:|
| Previous | 77.03 / 77.42 | 4.17 / 4.19 | 73.24 / 71.61 | 8 / 6 | 53 / 49 |
| Fitted enclosure | 87.65 / 88.26 | 3.54 / 3.51 | 83.20 / 81.19 | 8 / 6 | 53 / 49 |
| Exclude observed parts | 89.42 / 90.02 | 3.42 / 3.46 | 84.88 / 82.86 | 8 / 6 | 54 / 50 |
| Recount using material and endpoint confidence | 90.35 / 90.91 | 6.11 / 4.38 | 87.43 / 85.24 | 8 / 6 | 55 / 51 |
| Use remaining texture for the missing-part decision | 93.22 / 91.98 | 8.06 / 6.70 | 91.13 / 88.85 | 8 / 6 | 56 / 53 |
| Check rims | 93.22 / 91.98 | 8.20 / 6.80 | 91.11 / 88.84 | 8 / 6 | 54 / 51 |
| Check unexplained ends and protect count warnings | 93.22 / 92.89 | 10.30 / 7.60 | 91.24 / 89.69 | 8 / 6 | 50 / 48 |
| Include rare colors | 93.22 / 92.89 | 12.97 / 12.14 | 91.27 / 90.65 | 7 / 6 | 47 / 46 |

The fitted enclosure accounts for most of the logical gain. Large annotations dominate pooled Dice. The final mean logical Dice per defective bag is only 66.20% and 66.55%. Physical localization remains poor, with more than half of damaged bags missed. The recount alone lost small defects 033 and 071. Rim checks recovered both. No previously overlapping bag prediction became a complete miss in the final option.

## Across five products

| Option | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical misses of 561 | Physical misses of 432 | Healthy alarms of 575 |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 83.18 / 83.51 | 47.15 / 46.04 | 78.75 / 78.61 | 34 / 30 | 223 / 219 | 34 / 35 |
| Final | 88.29 / 88.39 | 50.84 / 51.26 | 83.95 / 84.16 | 33 / 30 | 217 / 216 | 33 / 35 |

The aggregate logical and combined scores exceed 80% in both runs. Breakfast boxes remain below 80% logical Dice individually. The earlier hybrid system is separate. This experiment still uses engineered shape assumptions, thresholds and combination rules. Benchmark errors informed the comparisons, so a blind test remains necessary.

## Verification

We refit the span networks and enclosure check for both seeds. We checked incoming masks against the previous bag counts. For each of 341 bag photos, the seven options matched pixel for pixel between direct inference and replay with cached detections, for 4,774 comparisons across both seeds. The other four collections retained their earlier counts. The full command below includes previous stages.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --enclosure
python -m unittest tests.test_site_enclosure
```
