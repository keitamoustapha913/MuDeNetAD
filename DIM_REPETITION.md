# Finding a faint object when the earlier warning is elsewhere

The [patch-copy experiment](PATCH_DENSITY.md) sometimes highlighted very large regions of dark packaging. We revisited a different practice task from the earlier mobile detector. A network sees clean crops and crops with synthetic repeating patterns at different angles, spacings, curvatures, contrasts and brightness levels. The target is the added pattern. The practice task encourages the model to detect faint objects. Earlier shuffled-pattern controls did not establish that it specifically learned periodicity.

## What changed

We estimated which pixels vary across good training photos. Thresholding the smoothed variation and choosing its largest connected region supplied the training crop bounds and the search mask. This removes the need to supply coordinates or fit a separate landmark model for this step. We estimated typical brightness in the same region.

We kept connected proposals darker than the learned median. We required both the sum and the average of their positive network scores to exceed the corresponding maximum on good training and validation photos. A response confined to a few pixels can have a high average. A broad, weak warning can have a high sum. The two criteria must hold on the same component.

The first inspector missed damaged bag 077 without a warning. The second had a 5,007-pixel warning on bag 076 with zero overlap. A fallback can help the first case only. We compared keeping the previous warning whenever it overlaps the new proposal against simply replacing any earlier warning. The overlap rule still carries risk if two unrelated warnings compete.

## Four training starts

We regenerated all 682 trimmed predictions and verified their marked, predicted and correctly highlighted pixel counts. We then evaluated all four versions of the dim network on both sets of spatial masks. The table shows structural Dice after keeping the old warning on any overlap and otherwise using a confident dim proposal when present.

| Earlier inspector | Before | Network 42 | Network 7 | Network 13 | Network 31 |
|---|---:|---:|---:|---:|---:|
| 42 | 73.27% | 73.70% | 74.04% | 73.03% | 73.60% |
| 7 | 76.80% | 76.80% | 78.35% | 76.57% | 78.37% |

Network 13 added a warning on good bag 076 with both inspectors. This is a different photo from damaged bag 076. Network 7 recovered 693 of 1,552 marked pixels on damaged bag 076. No threshold was fit to real defective images, but these comparisons guided the choice of correction.

## Reproduction

Use the screw-bag root, the [trimmed cache](PATCH_DENSITY.md) and separate output directories. Run the first command for 42 and 7, and the next two for 42, 7, 13 and 31. Group reports by seed in the corresponding dim_repetition, turned_repetition and dim_conflict archives.

```sh
python -m normal_parts.dim_repetition SEED ROOT PLAIN
python -m normal_parts.turned_repetition SEED ROOT TURNED
python -m normal_parts.dim_conflict SEED ROOT CROSS CACHE
python -m normal_parts.dim_conflict_results
python -m unittest tests.test_dim_conflict
```
