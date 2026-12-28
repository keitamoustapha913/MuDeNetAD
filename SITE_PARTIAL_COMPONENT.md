# Distinguishing a damaged part from a missing one

The shared [mobile inventory](SITE_MOBILE_MATERIAL.md) can issue a warning covering most of a bag when it cannot account for one of the expected parts. This works poorly when a part is present but damaged. An exploratory fit that combined previously trained components from different seeds issued twelve warnings larger than 50,000 pixels on 82 physically damaged bags. The annotations on those images were far smaller. We used that exploratory fit to investigate errors, then refitted each seed separately for evaluation.

## Learning without real damaged examples

Use the learned count to separate the highest-ranked candidates in each healthy image from the remaining candidates. Take a crop of each candidate, normalize it to 24 by 24 pixels and apply random rotations, translations and scale changes. Cover part of a high-ranked crop with a soft disk sampled from a low-ranked crop. The source rankings supply provisional labels. They can contain mistakes.

One convolutional network classifies each crop as intact, background or partially obscured. A second predicts the artificial damage mask. On healthy validation photos we measure the highest partial-class margin over competing classes and the highest mean predicted mask probability among the expected number of candidates.

At inspection both scores must exceed their respective validation maxima on the same candidate. Also require the original component score to be below its healthy tenth percentile. This last check was added after observing false alarms on confident intact candidates. If several candidates pass, the largest average mask probability wins. Resize the predicted mask to the crop extent and replace the inventory warning if the resulting mask is nonempty. This assumes one fault explains the warning. It could suppress a coexisting inventory error.

This is a retrospective experiment. It can only inspect damage close to a candidate recovered by the original template search. It has no direct mechanism for tears elsewhere in the packaging.

```bash
python -m normal_parts.site_inventory_check "$BAGS" --partial
python -m unittest tests.test_site_partial_component tests.test_site_mobile_material
```

## Separately trained runs

Each fit starts from the same healthy photos and learns its own candidates, classifier, decoder and thresholds. Both evaluate 122 healthy, 137 logically defective and 82 physically damaged bags. The baseline uses the same shared inventory settings with the partial check off.

| Seed | Method | Logical Dice | Structural Dice | Mean per damaged photo | Physical misses | Combined Dice | Healthy alarms |
|---|---|---:|---:|---:|---:|---:|---:|
| 42 | Inventory | 88.882% | 1.794% | 4.054% | 61 | 78.873% | 10 |
| 42 | Partial check | 88.882% | 2.656% | 10.221% | 53 | 80.907% | 10 |
| 7 | Inventory | 90.223% | 2.345% | 4.330% | 61 | 81.746% | 5 |
| 7 | Partial check | 90.220% | 3.195% | 10.945% | 51 | 82.514% | 5 |

The partial check reduced complete misses by eight and ten. Logical misses stayed at five and four, with a small decrease in pooled logical Dice at seed 7. Both starts pass the combined target. The remaining large inventory warnings on physical defects still dominate structural Dice. The partial check alone cannot solve the problem.
