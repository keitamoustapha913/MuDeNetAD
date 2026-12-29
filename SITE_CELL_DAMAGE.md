# Is a pushpin missing or broken?

A missing pushpin can justify marking an entire empty space. A broken pushpin may need only a few hundred pixels marked. In the second run, the previous detector marked 11,978 pixels on damaged tray 000. The annotated damage covered 534 pixels.

## Learning the difference

The experiment reuses the locations discovered in reduced images and maps them back to the original photographs. A color model estimates which pixels belong to the repeating parts. We sample four sites from every third healthy training photo and keep pieces at least three quarters of the typical component area.

From 372 healthy training photos we made 496 pairs per run. In one copy we removed the largest connected piece. In the other we cut it at a random angle, keeping roughly 15–75%. A small neural network with 16 hidden units looks at three measurements of the largest remaining piece.

- How large is it compared with a typical component?
- What fraction of the material in the site belongs to it?
- How much of its bounding rectangle does it fill?

When the network finds evidence of a fragment in a broadly flagged cell, we can use the expected shape to highlight the break. Otherwise we keep the original warning. The full experiment also checks bends, [break boundaries](SITE_CONSTRAINED_BREAK.md), [extra shapes](SITE_EXTRA_SHAPE.md), [discoloration](SITE_RECOLORED.md), [unexplained material](SITE_UNASSIGNED.md) and [surface changes](SITE_SURFACE_PATCH.md).

## Pushpin comparisons

Pairs show seeds 42 and 7. The three fragment decisions are alternatives. Subsequent rows build on the learned decision. A miss means zero overlap with the annotation.

| Step | Logical Dice (%) | Structural Dice (%) | Structural misses of 81 |
|---|---:|---:|---:|
| Previous predictions | 91.820 / 91.820 | 46.520 / 33.473 | 50 / 46 |
| Check component axes | 91.818 / 91.814 | 52.680 / 37.990 | 24 / 20 |
| Always accept proposed breaks | 82.910 / 80.470 | 62.004 / 62.683 | 8 / 7 |
| Require any visible material | 91.818 / 91.520 | 62.004 / 62.683 | 8 / 7 |
| Learn fragment versus absence | 91.818 / 91.814 | 62.004 / 62.683 | 8 / 7 |
| Constrain break outlines | 91.818 / 91.814 | 62.639 / 63.331 | 8 / 7 |
| Extra shapes | 91.818 / 91.814 | 72.492 / 72.755 | 8 / 7 |
| Discoloration | 91.818 / 91.814 | 77.019 / 78.172 | 8 / 7 |
| Unexplained material | 91.818 / 91.814 | 84.191 / 82.754 | 5 / 4 |
| Surface changes | 91.818 / 91.814 | 85.540 / 84.395 | 4 / 3 |
| Refine overlapping warnings | 91.818 / 91.814 | 85.540 / 86.111 | 4 / 3 |

The last refinement changed only damaged photo 059 in seed 7. Predicted area fell from 2,163 to 1,432 pixels while correct overlap rose from 1,076 to 1,321. Removing any one damaged photo kept structural Dice above 85% in both runs, with minima of 85.110% and 85.712%.

All 91 logical photos retained identical pixel counts. Healthy alarms rose from zero to 1 and 2 of 138, which also affects pooled Dice. Mean structural Dice per damaged photo reached 77.463% and 79.353%. Increasing the axis threshold to suppress healthy alarms lost damage detections. Decisions about thresholds and combining proposals used benchmark feedback. This remains a retrospective hybrid experiment.

## Five-product experimental results

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Structural misses |
|---|---:|---:|---:|---:|
| Juice bottle | 86.872 / 87.011 | 85.876 / 86.092 | 86.758 / 86.917 | 1 / 0 |
| Breakfast box | 86.106 / 82.405 | 72.628 / 63.229 | 82.687 / 78.500 | 45 / 45 |
| Screw bag | 80.299 / 85.074 | 50.233 / 50.617 | 79.781 / 84.527 | 37 / 32 |
| Splicing connectors | 95.492 / 95.432 | 85.133 / 85.352 | 94.940 / 94.895 | 13 / 13 |
| Pushpins | 91.818 / 91.814 | 85.540 / 86.111 | 91.726 / 91.733 | 4 / 3 |
| **Pooled** | **87.044 / 87.657** | **75.622 / 69.575** | **85.859 / 86.071** | **100 / 93** |

Across 1,568 photos, both runs missed 12 of 561 logical cases. Healthy alarms totaled 15 and 21 of 575. Mean combined Dice per defective photo was 69.156% and 69.424%. The other four products retained their previous counts.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --cell-damage
python -m unittest discover -s tests -p 'test_site_cell_damage.py'
```

The verification reused upstream models and predictions, refit the new stage from original photos, reproduced the intermediate comparisons through the surface check and checked every stage against reference image classes, annotation sizes and valid overlap bounds. The site test suite passed 1,593 tests.
