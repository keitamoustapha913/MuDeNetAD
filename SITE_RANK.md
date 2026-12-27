# Which two parts belong to the same length group?

One remaining logical miss came from a bag containing three screws. The pair comparison could choose one long and one short screw, see a valid combination and stop. Even a correct length measurement cannot find the extra part if it never considers the third candidate.

## Checking the inventory before measuring a pair

Only the existing mobile route qualified. We reused the [ranked surplus model](RANK_SURPLUS.md) on every photograph, including physical damage and healthy examples. It learns a typical pair from normal images. A neural network learns to distinguish the two likely components from a third, usually distracting candidate. A second network ranks viewing directions and a third estimates endpoints. The system compares the resulting length groups with the normal inventory. If removing either of two interchangeable objects would restore that inventory, it outlines both.

On bag 060 the three estimated lengths were 51, 81 and 56 in the first run, close to the learned lengths of 54 and 80. The detector marked both short components and covered 6,029 of 7,368 annotated pixels. The second run covered 6,042.

## Why three high responses can be misleading

On physically damaged bag 031, a damaged surface looked like a third component. Two projected silhouettes shared 1,367 pixels in seed 42 and 1,365 pixels in seed 7. We reject overlapping silhouettes before expansion. The alternative alignment already checks this. We also require a positive response at the weakest of the three original landmarks. This protects an existing physical damage warning when the patch classifier alone supports the extra part.

| Rule | Mean logical Dice per bag, 42 / 7 | Structural Dice, 42 / 7 |
|---|---:|---:|
| Previous | 74.05% / 75.89% | 85.64% / 85.37% |
| Only fill empty predictions | 74.69% / 76.53% | 85.64% / 85.37% |
| Allow replacements | 77.71% / 79.14% | 84.92% / 79.87% |
| Also require separate silhouettes | 77.71% / 79.14% | 85.64% / 82.12% |
| Also require positive landmark evidence | 77.71% / 79.14% | 85.64% / 85.37% |

Fresh fits of both seeds reproduced all scores and per-photo counts for the 341 test bags. The final rule changed 11 logical predictions in each run. It left four and three complete logical misses, addressed by the [alignment check](SITE_STEM.md). The decision rules were selected after inspecting benchmark errors. The model learned from normal photographs. These are development results.

## Reproduce

Run these commands in the project environment. The first two refit the landmarks, direction ranking, length and patch models and compare scores and per-photo pixel counts. The last compares controls on archived data.

```sh
python -m normal_parts.site_rank_check "$BAG" 42
python -m normal_parts.site_rank_check "$BAG" 7
python -m normal_parts.site_rank_results
```
