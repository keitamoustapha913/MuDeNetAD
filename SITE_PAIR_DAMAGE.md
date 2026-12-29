# Distinguishing a missing connection from a damaged one

After the [shared palette experiment](SITE_PALETTE_TRANSFER.md), the experimental detector missed 65 and 68 of 85 physically damaged connectors. The learned relationship between support size and wire color worked well for logical problems. But damage to the support could make it look like the wrong size. In six more photos a visible wire had too little of the expected color for the foreground detector. These triggered large warnings covering much of the space between the supports.

## Measuring the parts separately

We reuse the paired discovery that qualified for [support prediction](SITE_LINK_EDIT.md). The new review takes the learned axis, component sizes, depth and typical connection width from that fit. Only connectors qualified. Each stage below is compared on the same 312 photographs.

1. For empty predictions we tested the existing [path continuity models](SITE_SPAN_PATH.md). The direct rule checks thickness and shifts. The neural model trains on artificially thinned, doubled and displaced profiles. We kept the union of their flags.
2. We align and reflect [paired end views](SITE_SUPPORT.md) and summarize color coverage along 64 rows. A convolutional network predicts the affected rows and whether the entire end is affected. Training randomly reduces color coverage across a contiguous interval, the full end or neither. Both directions of each pair supply examples. A control sees the partner's profile as well. We retain the single-end model because partner information did not consistently help. We require a seven-row average above both 0.9 and the validation maximum. The validation maximum alone allowed healthy and logical errors. We preserve unusually thick connections.
3. On every third healthy training photo we use the visible colored path as an automatic training mask. A second network sees only grayscale intensity, variation and directional gradients at several scales relative to the learned path width. It learns to distinguish a continuous path from the textured background. When the original detector reports absence, a connected prediction spanning over 80% of the gap replaces that broad warning. In both runs the six damaged paths spanned the entire gap. The widest prediction on the 12 genuinely missing connections covered under 8% of the gap.
4. When a path spans the gap, the largest detached region sufficiently far from both ends can indicate foreign material. Its area must exceed the largest healthy validation example and the square of the learned width. This found five detached regions, four on photos previously missed entirely.
5. The geometry comparison reuses the [expansion check](SITE_EXPANSION.md) and tests extra supports away from both ends. If a third detection is too small to be a support, we remeasure the path between the outer components. Two adjacent wires can merge into one detection and create a spurious third support. This recovered the remaining logical miss.
6. For whole-end warnings we cap the aligned width at the median healthy width. A final [aligned appearance check](SITE_ALIGNED_SUPPORT.md) learns to distinguish healthy patches at their usual positions from reassigned patches. It only acts on empty predictions.

These checks include engineered thresholds, geometric assumptions and a hand-selected order. We inspected test errors during development. The comparison cannot establish performance on an unseen product or on a blind benchmark.

## Connector comparisons

Pairs show seeds 42 and 7. The direct and learned path rows are alternatives. The single-end and paired-end models both start from the union of path checks. The grayscale and subsequent checks continue from the single-end result.

| Method | Structural Dice | Mean Dice per damaged photo | Structural misses | Logical misses |
|---|---:|---:|---:|---:|
| Previous | 22.098 / 22.458% | 7.099 / 6.780% | 65 / 68 | 13 / 13 |
| Direct path | 22.624 / 22.999% | 16.251 / 16.093% | 44 / 47 | 1 / 1 |
| Learned path | 22.701 / 23.073% | 16.990 / 16.746% | 44 / 47 | 1 / 1 |
| Both path checks | 22.761 / 23.143% | 18.003 / 17.835% | 42 / 45 | 1 / 1 |
| Single end | 58.845 / 59.067% | 38.902 / 39.456% | 25 / 25 | 1 / 1 |
| With partner | 58.348 / 59.128% | 37.606 / 39.645% | 27 / 25 | 1 / 1 |
| Grayscale path | 77.739 / 77.924% | 43.674 / 44.229% | 25 / 25 | 1 / 1 |
| Detached material | 80.360 / 80.546% | 47.990 / 48.580% | 21 / 21 | 1 / 1 |
| Expansion and third detections | 84.092 / 84.299% | 49.560 / 50.093% | 21 / 21 | 0 / 0 |
| Limit whole-end depth | 84.760 / 84.972% | 49.850 / 50.383% | 21 / 21 | 0 / 0 |
| Aligned appearance | 85.133 / 85.352% | 55.633 / 56.212% | 13 / 13 | 0 / 0 |

Connector logical Dice reached 95.492 / 95.432% and combined Dice reached 94.940 / 94.895%. All 108 logical photos had some overlap and all 119 healthy photos remained clear. The structural improvement came partly from reducing the area of incorrect warnings. Grayscale path recovery alone raised pooled Dice by almost 19 percentage points while leaving the number of complete misses unchanged.

## Validation and sensitivity

We separately refit paired discovery and compared grayscale predictions against the automatically generated color masks on 60 healthy validation images. Training on matching labels produced a spanning prediction on 59 images per seed and pooled overlap of 90.86 / 90.49%. Shifting the labels by one example produced zero and 60 spanning predictions but only 0 / 2.16% overlap. Spanning the gap alone does not demonstrate correct localization. These reference masks come from another detector and are not independent manual annotations.

Removing one damaged connector at a time gave structural Dice ranges of 84.17–85.64% and 84.41–85.86%. Omitting any of 15 and 7 individual photos respectively took the score to 85% or below. Both runs missed the same 13 damaged connectors, numbered 000, 001, 003, 004, 007, 011, 012, 013, 017, 019, 025, 030 and 040. Every one had an empty prediction.

## Experimental results across five products

| Metric | Previous | With paired damage review |
|---|---:|---:|
| Pooled logical Dice | 87.019 / 87.633% | 87.045 / 87.657% |
| Mean logical Dice per photo | 78.617 / 78.653% | 80.472 / 80.505% |
| Pooled structural Dice | 67.994 / 62.052% | 75.150 / 68.687% |
| Mean structural Dice per photo | 35.709 / 35.729% | 45.259 / 45.455% |
| Pooled combined Dice | 85.013 / 85.198% | 85.811 / 85.964% |
| Mean combined Dice per photo | 59.950 / 59.979% | 65.153 / 65.256% |

Logical misses fell from 25 to 12 of 561 in both runs. Structural misses fell from 198 / 191 to 146 / 136 of 432. Healthy alarms remained 14 / 19 of 575. The other four products retained their exact incoming records. The stronger hybrid results remain separate.

We repeated the new fits from the connector photos using the cached upstream bridge and palette results. All 11 comparisons reproduced their per-photo counts for both seeds. We checked classes, annotated areas and overlap bounds for all 1,568 photos per seed against freshly loaded annotations. We computed the aggregate results from the per-photo counts.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --paired-damage
python -m normal_parts.site_gray_path_check .artifacts/five/splicing_connectors
python -m unittest discover -s tests -p test_site_pair_damage.py
```
