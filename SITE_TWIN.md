# Does a pair have the wrong lengths or is there an extra part?

A healthy bag usually contains one shorter and one longer screw. When two long screws appear, either could be the one that should have been short. The detector should mark the extra length on each. When a third screw is present and the other two form a normal pair, a whole part is extra. In that case the two interchangeable candidates both need full outlines.

The [previous detector](SITE_CONFLICT.md) often covered only a narrow strip at the end of each screw. A small direction error near the head could move that strip off the shaft. If the third detection was weak, the system could also mistake an extra screw for two incorrect lengths.

## Learning from good photos

1. Reuse the [mobile length model](SITE_SPAN_PARTNER.md) and its neural estimates of part locations and endpoints. Find the two frequent lengths in healthy contour proposals. Agreement across brightness levels on every third training photo supplied 54 confident training pairs.
2. Align those parts, compute the median appearance for each length and measure where the medians differ. This gives a common shaft width. Estimate head dimensions from the brightness profile near the start of the aligned examples. A convolutional classifier learns the two length groups from the automatically assigned examples, with shifts, tilt and brightness augmentation.
3. At inspection, compare each candidate with both healthy appearances within nine degrees of the original direction. An endpoint that stops almost immediately can trigger a full direction search when the count is unambiguous. The classifier checks the length assignment. A strong contradiction can preserve the previous warning.
4. Check whether three predicted outlines represent distinct objects. Reject large overlaps so a single screw viewed in two directions cannot count twice. With three separate objects spanning both length groups, mark both members of the duplicated group. For two similar lengths, refine the disputed intervals only when supported by the earlier prediction.

The network does not receive product names or annotated defects. The two-size assumption, search ranges, confidence checks, overlap thresholds, count logic and drawing rules are engineered. This stage revises existing warnings. It cannot initiate a warning on an empty prediction.

## Screw-bag replay

Each pair shows seeds 42 and 7. Pooled Dice includes healthy alarms. The mean gives each of the 137 logical photos equal weight.

| Method | Pooled logical Dice (%) | Mean logical Dice per photo (%) |
|---|---:|---:|
| Previous | 94.06 / 94.02 | 71.70 / 72.11 |
| Use the estimated width and original axes | 94.13 / 94.09 | 74.62 / 75.18 |
| Refine axes and check pairs with the classifier | 94.29 / 94.26 | 78.21 / 78.82 |
| Check triples and use nearest templates for length decisions | 94.60 / 94.54 | 81.32 / 80.95 |
| Check triples and use classifier confidence | 94.63 / 94.56 | 81.63 / 81.60 |

The template comparison treats the closest template as a confident decision. Both versions use the same earlier neural detections. The large gains came from geometry and inventory checks. Classifier confidence added 0.31 and 0.65 percentage points of mean logical Dice over the template comparison.

The final version improved 49 logical photos in each run. All healthy and structural predictions were unchanged. The number of logical bags above 80% Dice rose from 57 to 96 in seed 42 and from 56 to 94 in seed 7. On bag 059, correctly localized pixels rose from 957 to 8,006 of 10,226 in both runs. Complete logical misses stayed at five and four, including photo 022 in both runs.

A second fit reproduced the classifier weights, templates, dimensions and all four output masks on every one of the 341 bags in both seeds.

## Reproduction

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --twins
python -m unittest tests.test_site_twin
```

Compare `conflict_margin`, `twin_width`, `twin_align`, `twin_template` and `twin_inventory`. The [five-product summary](FIVE_PRODUCT_PROGRESS.md) uses archived counts for the other four products. This experiment used cached previous masks and a fitted upstream detector. Test failures informed development. Full pipeline reproduction and independent blind testing remain necessary.
