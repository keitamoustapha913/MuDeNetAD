# Which compartments are affected when materials mix?

The [local texture network](SITE_NOVEL.md) left large errors in breakfast boxes. An exploratory check comparing the whole region with normal patch distributions also responded to small stains. A broad appearance change alone did not justify narrowing those warnings.

Five damaged boxes showed the opposite error. Material from two regions had mixed, but the mask covered only one. In box 076 the detector marked 73,572 pixels and covered 69,269 of 109,300 affected pixels. Enlarging every warning would hurt cases where only one region was incorrectly filled.

## Learn which appearances moved in both directions

Use the same normal-only selection as [regional diversity](SITE_ASSORT.md). The collection must use spatial inspection and have a single appearance group. Only breakfast boxes qualified. The [region classifier](SITE_DENSITY.md) learns to predict the original region of each patch from normal images. For each pair of learned regions A and B, average the probability of B over patches in A. Repeat in the reverse direction.

For each direction subtract the normal validation median and divide by the distance from that median to the validation maximum, with a denominator floor of 0.01. Take the smaller score across classifier starts 42 and 7. Both directions must exceed one and at least one must exceed three. When several pairs qualify, choose the largest directional score. Combine the two region masks and expand by one grid cell. Replace a prediction only if the new mask has greater area. The policy uses no product names, region indices or annotated defects as inputs.

## Development benchmark

Each pair lists the two underlying detector runs. Both share the same two-classifier exchange decision.

| Breakfast-box policy | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Physical misses of 90 |
|---|---:|---:|---:|---:|
| Previous | 84.74 / 84.67 | 65.84 / 65.74 | 81.23 / 81.12 | 57 / 53 |
| One direction exceeds three | 68.69 / 68.65 | 64.11 / 64.20 | 68.33 / 68.32 | 57 / 53 |
| Both exceed one | 84.74 / 84.67 | 71.11 / 70.97 | 82.37 / 82.25 | 56 / 52 |
| Both exceed one and one exceeds three | 84.74 / 84.67 | 71.66 / 71.52 | 82.55 / 82.43 | 57 / 53 |

The weaker two-way check also covered the small stain in box 029 by marking 114,132 pixels for a 4,310-pixel defect. The stronger check avoids that expansion. Only structural photos 076, 078, 079 and 080 changed. Box 076 now covers 107,202 affected pixels. Box 081 still has insufficient evidence in the reverse direction.

Across five products pooled structural Dice rose from 60.96% / 61.28% to 64.78% / 65.03%. Mean Dice per damaged photo rose only from 35.55% / 36.19% to 35.73% / 36.37%. Physical misses stayed at 191 / 187 and good alarms at 23 / 26. Logical Dice stayed at 85.83% / 85.76% and combined Dice reached 83.98% / 83.94%. The experimental detector still passes ten of fifteen targets. Test failures informed the rule and thresholds. These four large corrections do not establish better small-defect detection or generalization to new collections.

## Reproduction

Supply the five data directories in the shell array named roots. The second command also works from the committed scores and overlap counts.

```bash
python -m normal_parts.site_exchange_check "${roots[@]}"
python -m normal_parts.site_exchange_results
python -m unittest tests.test_site_exchange
```

A fresh live fit on breakfast boxes used masks with the previous predicted areas as placeholders, since the decision reads only that area. All 275 replacement decisions agreed with the seed 42 replay, and the four new masks matched the saved intersection and area counts.
