# Finding a smaller copy of a familiar part

The [previous experimental inventory detector](SHARED_DENSE_COLOR_CONTEXT.md) left bag 070 blank in both runs. The bag has an extra small ring near the tip of a screw. The detector already knew what a normal ring looked like. Searching at the usual size gave a stronger response on the normal parts.

## How it works

The [new study](normal_parts/shared_dense_miniature.py) discovers a recurring pattern and its count from the first 96 healthy training photos. It found four compact parts and a 55-pixel-wide reference patch. On a photo without an existing warning it searches for the same pattern at half, five eighths and three quarters of its usual width. The strongest match on bag 070 was a 34-pixel window with a score of 0.783.

The search uses normalized correlation. A separate small convolutional network learns to draw the outline. For each training photo we find the strongest ordinary match, estimate its foreground by local brightness and paste a smaller copy at a random location. The pasted shape supplies the training label. The network receives relative brightness and the resized reference pattern. Neither step uses real defect labels.

## Calibration and simulated defects

The highest small-pattern score among 96 training and 60 validation photos was 0.586. Three of the remaining 264 healthy training bags exceeded that threshold. Using all 420 healthy references raised the maximum to 0.668. Those 264 now contribute to calibration and cannot serve as independent evidence of the final false alarm rate.

We inserted a smaller part into each of the 60 validation photos at each scale. The table counts examples where the threshold was exceeded and the positive part of the template overlapped the inserted mask. Both seeds saw the same edited images. The usual-size search missed every insertion even when we ignored its threshold and examined its strongest match.

| Inserted width | Usual size | Smaller sizes, original threshold | Smaller sizes, expanded threshold |
|---|---:|---:|---:|
| 50% | 0 / 60 | 52 / 60 | 49 / 60 |
| 62.5% | 0 / 60 | 51 / 60 | 40 / 60 |
| 75% | 0 / 60 | 51 / 60 | 47 / 60 |
| Total | 0 / 180 | 154 / 180 | 136 / 180 |

The stricter threshold lost 18 synthetic hits. These edits use the same generator as training. They check the effect of size and calibration on familiar backgrounds. They cannot establish accuracy on new products.

## Real test results

Only one of 341 predictions changed in either run. Both thresholds recovered bag 070. Of its 685 annotated pixels, the network highlighted 515 / 511 correctly and zero incorrectly. The brightness check covered 601 correct pixels and 36 incorrect ones. Pairs below show seeds 42 and 7.

| Outline | Dice on bag 070 | Mean structural Dice per damaged photo | Pooled structural Dice |
|---|---:|---:|---:|
| Previous | 0 / 0% | 72.109 / 71.248% | 83.016 / 82.653% |
| Resized template | 86.31 / 86.31% | 73.162 / 72.301% | 83.225 / 82.862% |
| Local brightness | 90.92 / 90.92% | 73.218 / 72.357% | 83.248 / 82.884% |
| Neural outline | 85.83 / 85.45% | 73.156 / 72.290% | 83.223 / 82.858% |

The size search recovered the defect. Neural segmentation helped on simulated examples at the original threshold but gave a smaller outline than the brightness method on the one real recovery. The [full report](shared_dense_miniature.txt) lists the simulated mean Dice scores in template, brightness and network order, including zeros for misses.

With the expanded threshold and neural outline, physical hits rose to 76 / 75 out of 82. Both runs retained 134 logical hits out of 137 and zero alarms on 122 healthy test bags. Logical Dice stayed at 95.602 / 95.490%. Combined Dice reached 95.350 / 95.232%. The 85% structural target remains unmet on this experimental route.

The choice of scales and the foreground rule are hand designed. Test failures guided the work. This check can miss a second defect because it skips all existing warnings. The main five-product inspector is unchanged.

## Reproduce

Use the project Python environment from the repository root.

```bash
python -m normal_parts.shared_dense_miniature_report .artifacts/cross/screw_bag \
  42 shared_dense_color_pairs_42.txt.xz 7 shared_dense_color_pairs_7.txt.xz
python -m unittest tests.test_shared_dense_miniature
```

To regenerate the frozen input masks, add `--save-to DIRECTORY` before the first seed in the [color pair command](SHARED_DENSE_COLOR_CONTEXT.md#reproduce). Use an empty directory.
