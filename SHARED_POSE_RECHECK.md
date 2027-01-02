# Does an intact component still look missing after alignment?

Bottle 075 has a missing upper label and a visible lower label. The [alignment network](SHARED_POSE_ANCHOR.md) moved the warning to the right part of the photograph, but it carried the incorrect lower warning along with it. Once aligned, the component network recognized the lower label inside its normal range. The earlier inspector had already made its decision using the displaced view.

## Recheck the decision

1. Refit the earlier component and alignment networks from healthy photos. Require a nonempty prediction that matches the original component placement warning exactly.
2. Estimate displacement as before. Keep the prior result for a displacement inside the healthy range or a move that would clip pixels.
3. Correct the image alignment and run the [component network](normal_parts/shared_placements.py) again. It checks each part's presence, location and appearance. Undo the corrected registration when projecting the warning into the original photo.
4. Use this new warning if it is nonempty. Otherwise retain the moved warning. We also evaluate a stricter option that keeps only pixels shared by both warnings and falls back to the moved warning when the intersection is empty.

The second pass uses the same weights and adds no training examples or product coordinates. The [live wrapper](normal_parts/shared_pose_recheck.py) takes the inspector *before* pose correction via `Inspector.attach(base, images, valid, seed)`. It includes the alignment step itself.

## Real photographs

Each pair shows seeds 42 and 7. Both recheck methods removed 15,472 / 13,744 false positive pixels on bottle 075. They kept all 16,066 correctly marked pixels, bringing Dice on that photo from 62.82 / 62.12% to 90.06 / 84.60%.

| Bottle metric | Move existing warning | Recheck after moving |
|---|---:|---:|
| Pooled logical Dice | 88.021 / 87.315% | 88.222 / 87.491% |
| Mean logical Dice per photo | 85.639 / 85.573% | 85.831 / 85.731% |
| Combined Dice | 87.851 / 87.214% | 88.027 / 87.367% |

This was the only real photo that changed among 1,568 in each run. Only bottles qualified for the earlier component placement model. All physical predictions, healthy alarms and hit counts stayed unchanged. The benchmark guided this change, so the one real improvement is weak evidence about new products.

## Controlled removals

We covered one discovered component at a time with a random solid color in each of 54 healthy validation photos. We then simulated an alignment error of up to 12 grid cells along each axis. We measured overlap with the covered box on the alignment grid, counting blank results as zero. Each run used 108 edits. These tests use the same validation photos that set the original healthy alignment limits. They are a diagnostic of the mechanism.

| Method | Mean Dice | Improved | Worsened | Zero overlap |
|---|---:|---:|---:|---:|
| Move existing warning | 43.987 / 41.163% | — | — | 2 / 7 |
| Intersection | 60.778 / 57.186% | 69 / 68 | 0 / 0 | 2 / 7 |
| Full recheck | 60.778 / 57.638% | 69 / 69 | 0 / 0 | 2 / 6 |

We selected the full recheck because it recovered one more simulated removal in the second run. It can replace an incorrect nonempty warning even when the new outline is disjoint. That flexibility also risks moving a correct warning to the wrong component. Neither option can recover a blank first pass.

## Reproduction

From the repository root with the five datasets unpacked, run

```bash
.artifacts/vision/bin/python -B -m normal_parts.shared_pose_recheck_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_pose_recheck.txt -
```

The [report](shared_pose_recheck.txt) uses [frozen predictions](SHARED_PALETTE_REFINE.md#reproduction) from before alignment. The prior column includes the earlier neural alignment. Metric rows give logical Dice, logical hits, structural Dice, physical hits, combined Dice, healthy alarms and mean structural Dice. Logical means are listed separately. Change rows give logical improvements, logical regressions, physical improvements and physical regressions. Edit rows give sample count, mean Dice, improvements, regressions and zero-overlap count.

A second fit and recount with cached annotations reproduced all 22 bottle rows. The live wrapper matched the reported full recheck on all 330 bottle predictions per run.
