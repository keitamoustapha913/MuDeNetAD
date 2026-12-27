# Is the label damaged or is the combination wrong?

A missing leaf on a fruit icon and an intact fruit icon paired with the wrong liquid both confused the previous inspector. In bottle photo 028 the marked damage covered 301 pixels, but the earlier warning covered 49,157. The new warning at seed 42 covers 432 pixels, including 295 marked pixels.

## Learning normal appearance in two places

The [patch tracker](MODE_TRACKS.md) locates the moving labels. For each automatically discovered product variant we average aligned normal patches and measure how much each pixel varies at three smoothing scales. We select the closest normal template by average squared error after accounting for local variation. A strong local deviation relative to normal validation examples produces a small warning within the tracked patch.

For the patch with the largest appearance differences across variants, we find the interior area that varies most. We search for its template throughout the patch. This allows an intact symbol to move independently of the surrounding label. If a quarter-turn, half-turn or three-quarter-turn clearly improves a poor match, we test marking the full patch as rotated.

A small neural network predicts the product variant from local color and position. Its training labels come from clustering normal photos. It samples visible material outside the moving patches. At inspection time each cross section votes on whether its appearance agrees with the recognized symbol. The algorithm finds a contiguous interval of disagreement starting at the material boundary learned from normal photos. It excludes the moving patches from this interval.

## Which explanation takes priority?

The inspector preserves previous [extent](LAYER_EXTENT.md) and missing or displaced patch warnings. It then considers a rotated patch, a material mismatch with a confidently recognized symbol, a local defect and finally a lower-confidence material mismatch. This order, the single interval assumption, rotation candidates, smoothing scales and thresholds are manually chosen. Only bottles qualified for the earlier moving-patch search. No product coordinates or fruit names enter training.

## Results

| Bottle measurement | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Logical Dice | 82.33% → 89.65% | 81.40% → 88.60% |
| Structural Dice | 36.17% → 67.07% | 38.15% → 60.23% |
| Combined Dice | 73.20% → 86.63% | 74.09% → 85.61% |
| Mean structural Dice per photo | 12.91% → 52.10% | 12.53% → 51.47% |
| Completely missed physical defects | 60 → 23 | 65 → 23 |
| Completely missed logical defects | 17 → 5 | 18 → 6 |
| Alarms on good bottles | 0 → 0 | 1 → 1 |

Local patch comparisons alone raised structural Dice to 51.02% and 47.56%, but logical Dice fell to 77.86% and 76.85%. Giving priority to a material mismatch only when the symbol was recognized helped preserve true conflicts. Before checking rotation this combination reached 64.24% and 57.11% structural Dice. Rotation improved the pooled scores, though photos 090 and 093 illustrate a remaining error. The algorithm marked the entire rotated label when only the symbol was annotated.

Two separate fits produced byte-identical compressed reports at both seeds. The two seeds still differ substantially on structural Dice, and both remain below the 85% target.

## Reproduction

Run `python -m normal_parts.track_residual_results` to replay the counts. To refit the eligible collection, create an empty output directory and run the following.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.track_residual_check ~/Downloads/juice_bottle OUTPUT_DIR
python -m normal_parts.track_residual_results OUTPUT_DIR
```

The five-product replay replaces affected counts on the [previous baseline](INTRUDER.md). It retains prior predictions for the other four products. The design used benchmark feedback. This measures repeatability on the development photos, and a blind test is still needed.
