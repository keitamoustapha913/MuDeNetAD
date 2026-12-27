# Checking both endpoints before changing a length warning

Some intact parts looked short when the first detector followed the wrong direction. The [previous stage](SITE_RIM.md) flagged 9 and 12 of 122 healthy bags. An independent model learns to locate a pair of components and measure their lengths from normal examples. We use its predictions in two ways.

* To clear a warning, the pair must look normal in the original image and all three quarter turns. The sum of the two absolute length errors in the original view must fit within one learned tolerance. Evidence for an additional part prevents clearing.
* To move the warning, the second model must confirm a discrepancy under independent alignment and pass its rotation checks. We limit area growth by the learned ratio of long to short lengths. This guard is a heuristic.

The live check requires the current mask to equal both the original mobile prediction and the dense length mask pixel for pixel. It skips extra peaks. The archive replay uses matching areas as a proxy for identity and excludes compact inventory alarms. All 53 and 59 changed rows also had the same original hit counts as the dense masks. This does not prove pixel identity.

## Screw bag results

Each pair shows seeds 42 and 7. Means give each defective photograph equal weight.

| Check | Logical Dice | Mean logical Dice | Structural Dice | False alarms | Logical misses |
|---|---:|---:|---:|---:|---:|
| Previous | 84.49 / 84.49 | 68.60 / 69.43 | 80.65 / 78.68 | 9 / 12 | 6 / 5 |
| Move only | 84.79 / 84.81 | 75.92 / 76.91 | 80.68 / 78.70 | 9 / 12 | 5 / 5 |
| Clear only with four votes | 84.49 / 84.53 | 68.60 / 69.24 | 80.86 / 80.14 | 7 / 6 | 6 / 6 |
| Both without error and area guards | 84.79 / 84.85 | 75.92 / 76.72 | 80.89 / 80.16 | 7 / 6 | 5 / 6 |
| Both with guards | **84.73 / 84.82** | **74.05 / 75.89** | **80.89 / 80.16** | **7 / 6** | **5 / 4** |

The unguarded version lost overlap on logical cases 089 and 093 in seed 7. The guards preserve those detections at a cost in mean Dice. Neither guarded run lost all overlap on any previously localized defect. Physical misses stayed at 6 and 7 of 82. Combined Dice reached 84.67% and 84.76%. Both runs still pass 14 of 15 pooled thresholds. Benchmark failures informed these choices. Independent evaluation remains necessary.

## Reproduction

Run `python -m normal_parts.site_length_check BAG_ROOT` to fit the paired model on normal examples and verify rotation votes. Run `python -m normal_parts.site_length_results` for the archived comparisons and `python -m unittest tests.test_site_length` for decision tests. The live function is `normal_parts.site_length.inspect` after the rim check with the existing mobile inventory and a fitted MobileExtent.
