# Choosing how much of a compartment to highlight

The [previous detector](SITE_CONFIRM.md) sometimes highlighted an entire compartment for local damage and sometimes stopped at one compartment when two had mixed. These are opposite errors in the size of an existing prediction. This experiment compares material movement between learned regions with the area of unfamiliar patches. It cannot recover an empty prediction.

## Decision and controls

The single-appearance spatial route selected only breakfast boxes. Two neural patch classifiers estimate how much material typical of one region appears in another. Take the smaller score across the two fits for each direction, then choose the strongest off-diagonal direction. Independently estimate [local patch deviations](SITE_OUTLIER.md) with two normal reference banks. The scores are relative to normal validation extremes. The following selection rules were designed after examining benchmark errors.

- For transfer above three times the normal range and a positive reverse shift, consider the union of both regions. Expand only if this increases the current area by less than double and both local outlines cover less than two thirds of the current area. This limits expansion when most of the original region already looks unfamiliar.
- With weaker transfer, review predictions larger than one eighth of the photo. If the learned balance score does not exceed the stronger local peak and that peak exceeds one, use its 40% core when its 20% outline is smaller than a third of the original prediction.
- Otherwise use the current run's 20% outline if both local peaks exceed 1.1, transfer exceeds both peaks and both outlines are smaller than a third of the current prediction.

Both runs use the same two reference banks and two material fits. The percentages for local outlines are fractions of the peak score. The area checks compare sizes only and do not establish spatial overlap.

| Breakfast box experiment | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Previous | 86.96 / 86.28 | 83.48 / 81.18 | 86.19 / 85.68 |
| Both changes without expansion size limits | 83.37 / 83.38 | 79.36 / 79.23 | 82.45 / 82.47 |
| Expand only | 86.96 / 86.28 | 84.79 / 82.47 | 86.49 / 85.97 |
| Shrink only | 86.96 / 86.97 | 84.88 / 84.61 | 86.52 / 86.52 |
| Both changes with size limits | 86.96 / 86.97 | 86.19 / 85.92 | 86.82 / 86.82 |

Pairs are seeds 42 and 7. On damaged box 081, true overlap increased from 68,981 to 104,815 of 105,590 pixels. On box 030 the original outline covered all 19,010 damaged pixels but marked 88,692 pixels. The smaller predictions retained only 10,155 / 10,865 true pixels in 20,812 / 24,137 predicted pixels. This improved Dice at a cost in recall. On good box 007 the second run shrank a false alarm from 79,437 to 4,774 pixels. The first run already used that smaller outline.

Mean structural Dice per damaged box moved from 34.49 / 38.39% to 34.87 / 38.76%. Complete physical misses stayed at 44 / 40 of 90. The pooled gain depends on very few photos. These results do not establish generalization.

Across all five products the experimental detector now passes 11 of 15 pooled targets at both starts. Logical Dice is 86.33 / 86.28%, structural Dice 77.11 / 76.91% and combined Dice 85.54 / 85.49%. The other four products were unchanged. The next priority is recovering small missed defects.

## Verification

Run the replay from the repository root. The live checks take the breakfast-box dataset directory as the first argument. They refit this stage from normal photos, use placeholders with the prior predicted areas, verify unchanged decisions and recount every changed mask against the original annotations. Earlier stages are replayed from saved measurements.

```bash
python -m normal_parts.site_shade_results
python -m normal_parts.site_shade_check .artifacts/cross/breakfast_box 42
python -m normal_parts.site_shade_check .artifacts/cross/breakfast_box 7
python -m unittest tests.test_site_shade
```

Both fresh fits matched all 275 replayed decisions and counts per run.
