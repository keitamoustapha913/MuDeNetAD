# Can the model find a small part that identifies the product variant?

After the [continuity experiment](SITE_GAP.md), breakfast boxes accounted for the largest total logical pixel error. Bottles had a particularly concentrated source of error. In 22 examples a familiar icon appeared on an incompatible liquid. Many existing masks were empty or covered only a small part. The earlier [whole-image classifier](SITE_HIDE.md) could also see the liquid, so it could predict the group without recognizing the icon.

## Finding a useful location from normal photos

We reuse the color histogram groups and 144 by 144 images from the earlier experiment. The algorithm found one group on boxes, bags and pins, leaving their predictions unchanged. It found three groups each on bottles and connectors. For location selection we hide regions where average colors differ strongly between groups, plus a margin around those regions.

The first selector looked for local differences in average edge strength away from the hidden area. On bottles it selected a patch near the cap. The second selector compared 81 overlapping windows. Each window represents a patch by its average absolute grayscale detail in small cells. A kernel ridge classifier predicts the group on three held-out folds of normal training images. The selector keeps the location with the most correct predictions. Group discovery and masking use the full training collection, so these internal scores serve only for selection.

On bottles this found the fruit label with 318 correct predictions out of 335. On connectors the best location predicted 223 out of 360. Neither location was supplied to the model.

| Bottle classifier | Disagreements on 54 normal validation photos, starts 42 / 7 |
|---|---:|
| Edge strength, fixed patch | 34 / 32 |
| Held-out selection, fixed patch | 2 / 4 |
| Held-out selection, sliding classifier | 0 / 0 |

## Allowing the part to move

The sliding classifier searches a 40 by 40 crop at the selected location. It learns from randomly shifted and contrast-scaled crops. Each class takes its strongest response anywhere in the crop. Each response sees a 13 by 13 grayscale detail patch. The classifier sees unmasked local contrasts, so this experiment does not isolate the effect of spatial pooling or prove independence from surrounding color.

A warning requires both neural starts to disagree with the dominant color prediction. The probability of an alternative must exceed the maximum alternative probability on good validation photos for each start. The models can prefer different alternatives. We compare this with requiring confidence above the weakest matching validation prediction. Both starts share the same training photos and the alarm decision.

We also extract the precise patch that generated the highest response and compare it by cosine similarity with patches from the predicted group in normal training images. A separate check measures the mean squared distance between dominant colors and their nearest group mean. Both checks use the worst corresponding distance on normal validation images as their limit. A control compares the entire vector of neural scores with its nearest training example.

## Results on the development benchmark

The selected comparison uses the maximum validation alternative probability and requires both a familiar patch and familiar dominant colors. It replaces earlier predictions on alarms with the earlier group variation outline at 20% of peak variation. This remains a broad outline shared by all alarms in the collection. We compared alternatives after seeing test errors. These measurements are retrospective.

| Bottle measure | Previous, seeds 42 / 7 | With both checks |
|---|---:|---:|
| Logical Dice (%) | 63.00 / 63.36 | 70.06 / 70.21 |
| Mean logical Dice per defective photo (%) | 55.09 / 54.78 | 61.23 / 60.86 |
| Complete logical misses out of 142 | 26 / 26 | 18 / 18 |
| Structural Dice (%) | 49.80 / 54.03 | 53.47 / 56.78 |
| Mean structural Dice per defective photo (%) | 30.41 / 34.68 | 30.24 / 34.55 |
| Combined Dice (%) | 61.49 / 62.25 | 67.79 / 68.35 |

The patch check alone reached 70.39% / 70.52% logical Dice, but its structural Dice was lower at 51.99% / 54.89%. The dominant color check alone reached 67.19% / 67.45% logical Dice. The combined check flagged 18 of the 22 mismatches, two other logical defects and eight physically damaged bottles. It changed no other product. Broad outlines still harm some individual predictions. There were no additional alarms on good photos. We refitted the live stage on bottles and checked all 330 decisions against the archive. The same 28 alarms fired and all 28 proposed masks reproduced the archived overlap and area counts.

Across all five collections pooled logical Dice rose from 75.94% / 75.89% to 76.92% / 76.86%, structural Dice from 49.82% / 51.53% to 50.66% / 52.28%, and combined Dice from 73.60% / 73.75% to 74.47% / 74.61%. Complete logical misses fell to 51 / 48. Physical misses stayed at 261 / 250 and false alarms stayed at 21 / 23. This is a separate experimental pipeline. The strongest detector is unchanged.

## Reproduction

Run `python -m normal_parts.site_focus_check` with all five product directories as arguments. Repeat with `--energy` for the first selector and `--sliding` for the sliding model. Run `python -m normal_parts.site_focus_results` to audit the saved comparisons. The selected rows use support indices 3 and 5 for patch similarity and color familiarity. The live stage is `normal_parts.site_focus.inspect`.
