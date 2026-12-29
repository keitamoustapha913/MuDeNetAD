# Inspecting one recognized surface when its partner is uncertain

The largest remaining pixel error after the [smooth insertion check](SITE_SMOOTH_INSERT.md) came from damaged screw bag 031. Both runs marked 4,815 pixels and overlapped 855 of 929 annotated pixels. The two leading length estimates were 59 and 14 aligned samples in one run and 59 and 13 in the other. The expected lengths were 57 and 85 with a tolerance of seven. Requiring a valid pair prevented the [surface network](SITE_PITCH.md) from inspecting the first part.

## Learning the outline

For this optional check, we accept each of the two leading candidates independently if its measured length matches either normal length. We align and center the visible surface. We collected 211 and 212 supported views from every third healthy training photo for seeds 42 and 7.

We compare two sources of evidence at each position. The existing network estimates how unusual the surface repetition looks. A nearest-neighbor search estimates how far the local color and contrast are from healthy surface patches. We multiply these measurements at each position and average over the aligned view. The score must exceed the maximum over independently matched healthy validation views. These maxima were 6.271 and 1.387. The affected part scored 8.336 and 8.083. A high neural score alone also occurred on a misaligned healthy part.

We trained a small network on 240 synthetic coatings per run to predict the changed pixels from these two fields. We also compared three direct thresholds. All variants use the same decision to inspect the surface. To avoid replacing small warnings or inventory alarms, we reconsider areas between half and all of the [two-template area budget](SITE_COLOR_REVIEW.md). Only nonempty, smaller predictions can replace a warning.

## Screw-bag comparison

Pairs show seeds 42 and 7. Mean structural Dice gives equal weight to all 82 damaged bags.

| Outline | Pooled structural Dice (%) | Mean structural Dice (%) | Predicted pixels on 031 | Correct pixels on 031 |
|---|---:|---:|---:|---:|
| Incoming | 78.774 / 77.279 | 69.042 / 68.760 | 4,815 / 4,815 | 855 / 855 |
| Repetition network alone | 79.671 / 78.181 | 69.528 / 69.281 | 1,067 / 1,100 | 695 / 736 |
| Nearest neighbors | 79.748 / 78.249 | 69.664 / 69.397 | 1,342 / 1,282 | 917 / 907 |
| Product of both fields | 79.726 / 78.208 | 69.626 / 69.330 | 1,057 / 1,213 | 771 / 820 |
| Learned boundary | 79.747 / 78.244 | 69.661 / 69.388 | 1,352 / 1,287 | 919 / 901 |

We report the learned boundary to track progress toward learned localization. The nearest-neighbor threshold scored slightly higher in both runs. The experiment supports independent inspection on this example and provides no evidence of an advantage for the learned boundary over the simpler threshold.

**All improvement came from one photo.** No other counts changed, including the six complete structural misses in each run. Pooled structural Dice across five products reached 85.606% and 85.021%. Reverting this correction takes the second run back below 85%. Screw bags still fall short of the product target. The eligibility rule, transformations and synthetic coatings are engineered, and development used feedback from benchmark failures.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --single-surface
python -m unittest discover -s tests -p test_site_single_surface.py
```

We reused incoming records, inventory detectors and fitted repetition networks. We extracted fresh views and trained the new boundary network. A separate replay with cached crops and fields and a separately fitted boundary network reproduced all 341 final bag records at both seeds. All five alternatives passed class, reference area and overlap bounds checks across 1,568 photographs per seed. Only screw bags qualified for the upstream mobile inventory. Full retraining and blind generalization remain unverified.
