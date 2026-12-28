# An extra part outside the learned length groups

Bag 065 contains a small extra screw. In the [previous replay](SITE_DIM_MASK.md) the first run missed it entirely. The second marked 2,661 pixels but covered only 449 of the 1,699 annotated pixels.

## Why the candidate was lost

The existing neural detector proposed a third elongated part in both runs. Normal lengths cluster around 57 and 85 samples in the aligned view, with a tolerance of seven. The third proposal measured 40 and 29. Its scores of 2.488 and 1.442 fell below the ordinary surplus thresholds of 2.492 and 1.875. The normal duplicate logic also assigns candidates to the closest length group, which can include an innocent part when the extra object is shorter than either group.

The optional `--short-extra` review asks a narrower question. Are there two sufficiently long candidates and a separate, unusually short third candidate? Require the third axis to remain more than one learned component width away from both others. Ignore the first twelve columns excluded by the existing endpoint network. Require a stronger score than every qualifying healthy validation candidate and the existing weak detection floor. The resulting cutoffs were 1.470 and 0.672.

Compress the shorter learned silhouette along the third axis to its predicted length. Keep the existing warning if it already covers at least half the projection. Otherwise estimate a local brightness threshold with Otsu's method, close small gaps and select the connected material with the largest projected overlap. Fill its convex hull and include a small margin. Fall back to the projection when no material matches or the refined region exceeds twice the projected area.

The candidate detector and endpoint network are reused. The separation, overlap and refinement rules are engineered. We also trained an experimental convolutional segmenter on shortened healthy crops with the learned silhouettes as targets. At a 0.5 cutoff it scored only 66.72% and 68.09% Dice on this photo. We retained the simpler edge refinement.

## Paired replay

We recalibrated on 60 healthy validation photos per seed, reran neural candidate extraction for all 341 test bags per seed and applied the new check to the previous final masks. A second replay using cached candidate records reproduced all masks exactly. Earlier stages were reused. Two proposals passed the new score and geometry checks in seed 42 and four in seed 7. Only 065 had insufficient existing coverage.

| Measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Photo 065 Dice before review | 0.00% | 20.60% |
| Projection alone | 80.80% | 69.52% |
| Refined overlap / predicted pixels | 1,506 / 1,881 | 1,451 / 1,805 |
| Refined photo Dice | 84.13% | 82.82% |
| Pooled structural Dice before | 78.192% | 79.053% |
| Pooled structural Dice after | 78.712% | 79.956% |
| Mean structural Dice per damaged photo | 70.519% | 70.716% |
| Complete structural misses out of 82 | 5 | 6 |

Logical and healthy predictions were unchanged. We investigated this case after seeing test errors. The entire gain depends on one photo. Both runs use that same example, and replacing a warning could discard an unrelated defect on a product with multiple faults.

Run `python -m unittest tests.test_site_short_extra` for the decision checks. Compare the [shared inventory command](SITE_INVENTORY_TOTALS.md#reproduction) with and without `--short-extra`.
