# Does a small centering error change which part the network sees?

The [identity study](SHARED_PATCH_IDENTITIES.md) learned a recurring mix of two parts of one type and two of another. Its shared encoder flagged 5 / 2 of 122 healthy screw bags. The pattern that locates each part moves in steps of one cell on a 128 by 96 image. A small shift can place a bright rim or dark opening in a different cell.

**Using quarter-cell steps and ranking the candidates again cleared all healthy screw bag alarms in both runs.** Pooled logical Dice rose in both runs, but the detector missed two additional logical defects in one run and one in the other. The main inspector stays unchanged.

## What we measured

The same discovery and count stability checks ran on all five collections. Only screw bags qualified. We kept the original 21 candidates per photo, the frozen feature encoders and the same procedure for fitting the identity classifier on 96 healthy training photos. Validation used 60 other healthy bags. Scores from two seeds use the same test photos.

1. **Original** replays the earlier enclosure results.
2. **Fixed** reads the photo on a 512 by 384 grid and averages blocks of four by four pixels at the original locations. This controls for rounding and resampling.
3. **Refined** tries 25 offsets around each location, from minus half to plus half a cell in quarter-cell steps along each axis. We choose the crop with the strongest normalized match to the template discovered from healthy images. Only the identity features change. The original candidate order and count scores stay fixed.
4. **Rerank** also uses the refined crops for the count check. We refit the ranking weights on the refined features with the original provisional labels. The template-only control sorts the new correlation scores directly. We check the count again before learning the inventory. All versions keep the original grid coordinates for drawing outlines.

The quarter-cell spacing and search width are design choices. No part coordinates, part names or expected counts were entered. Ranking cannot recover an object absent from the initial candidates.

## Shared encoder results

Each pair gives seeds 42 and 7. The validation column measures how often the initial grouping reproduced the expected inventory before the classifier learned from intact sets. A hit requires at least one correct pixel.

| Method | Validation agreement / 60 | Healthy alarms / 122 | Logical hits / 137 | Pooled logical Dice | Mean logical Dice per photo |
|---|---:|---:|---:|---:|---:|
| Original | 55 / 52 | 5 / 2 | 50 / 48 | 73.700 / 76.330% | 28.931 / 29.091% |
| Fixed | 55 / 52 | 5 / 2 | 50 / 48 | 73.700 / 76.330% | 28.931 / 29.091% |
| Refined | 59 / 58 | 2 / 0 | 49 / 49 | 75.008 / 79.351% | 28.245 / 29.775% |
| Rerank | 59 / 58 | 0 / 0 | 48 / 47 | 76.839 / 76.883% | 28.467 / 28.406% |

Resampling alone left these scores unchanged. Moving the crops improved inventory agreement and reduced false alarms. Reranking removed the two remaining seed 42 alarms. Mean logical Dice per photo fell in both runs relative to the original. The pooled result gives more weight to large regions, including incorrect predictions on healthy photos.

## What transferred?

With reranking and identical outline rules, the shared encoder located more logical defects than either the pixel control or the encoder trained on the other four products. All versions still use healthy target photos for discovery, ranking or calibration and identity learning.

| Features | Logical hits | Pooled logical Dice | Healthy alarms |
|---|---:|---:|---:|
| Template ordering and normalized pixels | 37 / 37 | 60.675 / 60.675% | 0 / 0 |
| Learned ordering with normalized pixels | 41 / 41 | 68.606 / 68.606% | 0 / 0 |
| Untrained network | 40 / 43 | 67.024 / 71.486% | 0 / 0 |
| Encoder trained on all five | 48 / 47 | 76.839 / 76.883% | 0 / 0 |
| Encoder trained on the other four | 42 / 43 | 69.996 / 69.869% | 1 / 3 |

The last row shows that better centering does not consistently prevent false alarms with an unfamiliar product. The excluded encoder with refinement alone flagged 1 / 0 healthy bags.

## Can visible material narrow the warning?

For a shortage or a confident substitution, the detector highlights the estimated enclosure. A separate outline check subtracts occupied space. It finds the median healthy appearance and uses Otsu's method to choose a threshold for absolute brightness differences inside the enclosure. It closes small gaps at a scale derived from the learned patch width and fills visible outlines. If nothing remains it keeps the original warning. Extra-part masks stay unchanged.

With the shared encoder and reranking, subtraction raised pooled logical Dice by only 0.019 / 0.020 percentage points. Physical hits fell from 8 / 6 to 7 / 5 out of 82. Structural Dice fell from 1.356 / 1.073% to 1.182 / 0.927%. This is weak evidence for trimming. A damaged part can be exactly the visible material that is removed. Before trimming, combined Dice was 71.622 / 72.491%.

This standalone detector still covers one family of compact parts. Most logical defects and almost all physical damage remain unlocalized. A useful next test would determine which of the remaining misses involve other recurring families. Benchmark feedback informed these comparisons. They do not establish blind generalization.

## Reproduction

The [report](shared_patch_center_results.txt) starts with product, seed, representation, original candidate count and original training and validation count agreements. Inactive rows skipped refinement. Active rows give method, inventory, training and validation inventory agreements and validation photos without conflict evidence after classifier training. Unstable rows stop early. The next two blocks give the enclosure and trimmed results in order. Each lists logical Dice, logical hits, structural Dice, physical hits, combined Dice, healthy alarms and mean logical Dice per photo. Dice values are percentages.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=65536
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
.artifacts/vision/bin/python -B -m normal_parts.shared_patch_center "${roots[@]}" |
    diff -u shared_patch_center_results.txt -
.artifacts/vision/bin/python -B -m unittest tests.test_shared_patch_center tests.test_shared_patch_identities
```
