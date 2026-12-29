# Which end lost its attachment?

The [previous detector](SITE_PAIRED_BOUNDARY.md) found four shortened parts but marked both ends. The wrong rectangle included normal background. A previous attempt to infer orientation from the shaft interior [reversed all four decisions](SITE_OUTLINE_CORE.md). This experiment compares the narrow reflections at each visible end.

## Learning from normal parts

The optional `--tip-rank` check reuses the normal span detector to locate free tips. It measures how much brightness varies across the part at three widths. Each value is divided by the corresponding variation farther inside the same shaft. Sampling at native resolution preserves narrow highlights.

A small neural network learns to give a higher score to the free tip than to a strip five pixels farther in. This uses 352 normal spans. It correctly ranked 55 of 68 validation pairs at both seeds. A strip inside a healthy part is only a proxy for a broken end.

The check requires an exact match to the two rectangles from the bare-end detector. It keeps the lower-scoring end and projects the missing length using the closest expected intact size. The width covers the normal detector's transverse search window. This decision, the sampling widths and the proposed rectangle remain engineered.

## Sensitivity to alignment

One of the four decisions was sensitive to the estimated endpoint coordinates. On 024 we added independent uniform offsets from −1 to 1 pixel to each coordinate using NumPy default_rng(42). Only 146 and 155 of 200 perturbations retained the original decision. The other three photos retained all 200. We now compare each pair at 25 combinations of the original location and its four direct neighbors, taking the median score difference. All four decisions survived all 200 perturbations at each seed. This tests the ranking with fixed proposals, not the full detector under image transformations.

## Paired replay

We replayed all 341 upstream screw-bag predictions per seed. Refitting on cached healthy crops reproduced every network weight. The final median check preserved every unperturbed prediction. Only structural cases 024, 030, 037 and 040 changed relative to the preceding checkpoint.

| Method | Structural Dice, seed 42 / 7 | Mean per damaged photo, seed 42 / 7 |
|---|---:|---:|
| Both ends | 82.181 / 82.733% | 74.175 / 74.083% |
| Choose one original rectangle | 83.248 / 83.814% | 75.114 / 75.026% |
| Also estimate missing length and use the full search width | 83.856 / 84.390% | 75.916 / 75.791% |

| Photo | Correct pixels before → after, seed 42 | Correct pixels before → after, seed 7 |
|---|---:|---:|
| 024 | 874 → 1,251 | 879 → 1,240 |
| 030 | 940 → 1,434 | 902 → 1,449 |
| 037 | 868 → 1,203 | 868 → 1,203 |
| 040 | 882 → 1,404 | 934 → 1,357 |

A simple comparison of contrast at the widest sampling width chose the same end in all four unperturbed cases. We cannot attribute the improvement uniquely to neural ranking. We tried several feature sets and rectangle widths after inspecting benchmark errors. The two remaining misses at seed 42 and three at seed 7 were unchanged. Generalization needs a blind evaluation.

See the [shared command and raw pixel counts](SITE_INVENTORY_TOTALS.md).
