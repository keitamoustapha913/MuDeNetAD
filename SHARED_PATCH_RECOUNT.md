# Is a part missing or partly broken?

A missing part can make the whole bag incorrect. A broken part can leave a small damaged edge. The [patch experiment](SHARED_PATCH_ANCHOR.md) sometimes treated these situations alike. On three damaged bags in both runs, a low count of compact objects triggered a warning covering 146,170 pixels per photo. The actual damage covered 697, 928 and 471 pixels. These three predictions alone covered almost three times as many pixels as all 82 physical defects combined.

## A second look

The same patch encoder examined all five collections. Only screw bags passed the existing test for consistent compact counts. They had four recurring compact items. A low score on the fourth item triggered a second count in 16 test photos per run.

We reused the [earlier counting network](normal_parts/shared_dense_recount.py) on the current 128 by 96 image grid. It learns from the first 96 healthy training photos. It sees likely parts at the discovered centers and background at weaker candidates and random locations. In one version it sees intact parts. In the other we cover up to half of each training example with background and rotate the examples. Both versions use quarter turns.

The network scans the photo again. To count the last expected item, its score must exceed the strongest extra candidate across 60 healthy validation photos. We also tested requiring its center to fall within a quarter of the patch width of any original proposal. If both checks pass, highlight the local patch in place of the whole bag. The confidence rule, proximity tolerance and square outline are designed choices. The two detectors share training data and are not independent.

## What changed?

Each pair shows seeds 42 and 7 on the same 341 screw bag photos. All percentages are pooled pixel Dice. The starting point is the previous remaining-material check with replacement intervals.

| Recount | Changed photos | Logical | Structural | Combined |
|---|---:|---:|---:|---:|
| Disabled | 0 / 0 | 85.460 / 85.522 | 1.404 / 1.180 | 79.202 / 80.080 |
| Intact training, with or without agreement | 0 / 0 | 85.460 / 85.522 | 1.404 / 1.180 | 79.202 / 80.080 |
| Partly hidden training, score alone | 2 / 4 | 85.460 / 83.465 | 1.868 / 1.655 | 80.805 / 79.679 |
| Partly hidden training, location agreement | 2 / 2 | 85.460 / 85.522 | 1.868 / 1.655 | 80.805 / 81.721 |

The location check prevented two incorrect changes to logical warnings in the second run. Both runs narrowed the warnings on the same two damaged bags. Neither recovered a previously missed photo. The third broken part still triggered a whole-bag warning. The standalone experiment still overlaps only 9 / 7 of 82 damaged bags and flags 3 of 122 healthy bags per run. It needs a detector for physical damage even when the count looks normal.

These results describe a retrospective development experiment. Test errors informed the design, including the location check. Only healthy photos supplied training and calibration examples. The [main inspector](FIVE_PRODUCT_PROGRESS.md#shared-inspector-results) is unchanged.

## Reproduce

Run from the repository root with the five extracted collections in this order.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_patch_recount \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors}
.artifacts/vision/bin/python -B -m unittest tests.test_shared_patch_recount tests.test_shared_patch_anchor
```

The [report](shared_patch_recount_results.txt) lists product, seed and method, then the number of changed photos, logical Dice, logical hits, structural Dice, structural hits, combined Dice, healthy alarms and mean logical Dice per defective photo. Inactive means that the compact inventory check did not qualify for that collection.
