# Finding unusually large components

After the [exterior check](SITE_EXTERIOR.md), some of the largest screw-bag misses were extra components with a familiar opening and a wider rim. The earlier detector often highlighted another part. Subtracting the estimated inventory from a learned foreground map also left normal screws visible when nearby objects confused the orientation estimate.

## Learn from healthy images

Use the recurring component size and count discovered by the enclosure pipeline. Around each candidate center, sample brightness along 128 directions at distances scaled by the learned size. Keep the mean, variation and change in brightness at each distance.

Train a small neural network on every fourth healthy photo. Stretch the radial features of some high-ranking components by factors from 1.45 to 2.15 to simulate oversized parts. The original profiles and weaker candidates provide negatives. No defect images or product coordinates enter training.

During validation and inference, move each center toward the largest nearby smooth opening. Require a consistent rise in brightness around the center. Set the minimum strength from the fifth percentile of the expected components on healthy validation images. Require the network score to exceed both zero and the highest accepted validation score. Estimate the outer radius from the strongest subsequent drop in brightness.

## Screw-bag replay

Pairs give seeds 42 and 7. Pooled scores include healthy alarms.

| Variant | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Previous | 93.32 / 93.09 | 16.28 / 15.53 | 91.48 / 91.07 |
| Inner radius above healthy maximum with edge check | 93.22 / 92.99 | 33.27 / 30.51 | 91.81 / 91.43 |
| Neural score without center refinement | 93.32 / 93.09 | 31.66 / 28.89 | 91.89 / 91.48 |
| Neural score without edge check | 91.56 / 91.33 | 33.62 / 30.60 | 90.19 / 89.79 |
| Add the new mask to the previous warning | 93.32 / 93.09 | 31.31 / 28.75 | 91.72 / 91.31 |
| Replace the warning when both checks agree | 93.32 / 93.09 | 34.12 / 30.99 | 91.94 / 91.53 |

The radius rule accounts for much of the gain. The classifier avoided five additional replacements, including logical case 100. Removing the edge check added a healthy alarm in both runs. The diagnostic comparisons kept the other settings fixed.

Both runs improved all seven changed photos. Structural examples 061, 063, 069, 075 and 080 recovered overlap. Examples 078 and 079 already had partial overlap. No healthy or logical predictions changed. Mean Dice per damaged bag rose from 21.56% and 23.03% to 28.58% and 30.04%. Complete physical misses fell to 35 and 34 of 82.

## Verification and limitations

After refitting from the healthy photographs, direct inference reproduced the two replay variants pixel for pixel on all 341 bags in both runs. The other four products use archived counts. Across five products, structural Dice reached 77.49% and 76.31%, logical Dice stayed at 89.90% and 89.57%, and combined Dice reached 88.82% and 88.41%.

The network learns the appearance of an enlarged component under a hand-designed radial representation. The circular outline misses irregular edges. Replacing a prior warning could hide a simultaneous defect. These retrospective results need independent validation.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --ring-scale
python -m unittest tests.test_site_ring_scale
```
