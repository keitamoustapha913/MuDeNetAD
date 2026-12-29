# Is a component missing or partly visible?

The [standalone audit](SITE_COMPLETION_AUDIT.md) found that small defects could produce warnings covering 126,701 pixels. The [visible parts experiment](normal_parts/site_visible_parts.py) revisits only predictions equal to the full area learned from recurrent compact objects. It runs in the branch that also found two lengths of elongated objects. Only screw bags reached that branch in the five collections.

## Learning without manual labels

1. The earlier discovery step supplied candidate centers, a typical radius, two compact appearance groups and reliable pairs of elongated objects on 163 healthy training images. We drew approximate disks and lines over those images to train a convolutional network. Its loss rewards both pixel classification and agreement with the estimated area of each type.
2. Gradients that resemble the learned template vote for centers. We retain one extra peak as an example of a possible false match. A small network learns which radial brightness profiles look like genuine parts. We search around each candidate for the center with the most supporting directions. A second network predicts the compact type from individual directions, giving greater weight to directions that still look intact.
3. When little elongated material remains and the amount of visible foreground falls below the fifth percentile of healthy validation photos, the original missing-item interpretation stands. A compact peak must also beat the 90th percentile of validation spare scores. If the original template matches were reliable, the new type count can confirm a mismatch.
4. An unusual color can produce a local warning. For a broken rim we check whether the least supported part also has the darkest arc and mark that arc. The fallback covers bright or textured foreground. It can still mark several intact objects.
5. For a confirmed inventory warning we estimate where a missing part could have been. We expand the bounding rectangle of the learned positions by at most one learned radius where the package remains visible. We exclude dark background and pixels already occupied according to the convolutional network.

These are designed decisions. The network learns from provisional labels on normal images. The design and thresholds benefited from reviewing test failures and overlays. This experiment does not demonstrate blind generalization or a fully learned reasoning process.

## What made the difference?

Pairs show seeds 42 and 7. The starting point excludes the optional local appearance supplement.

| Screw bag stage | Pooled logical Dice (%) | Pooled structural Dice (%) | Pooled combined Dice (%) |
|---|---:|---:|---:|
| Previous | 81.116 / 80.405 | 2.920 / 2.895 | 68.114 / 68.423 |
| Review visible parts, keep original outline for inventory warnings | 82.513 / 81.802 | 12.238 / 10.997 | 80.845 / 80.194 |
| Also estimate available space | 91.019 / 90.218 | 12.238 / 10.997 | 89.258 / 88.523 |

| Five-product stage | Pooled logical Dice (%) | Pooled structural Dice (%) | Pooled combined Dice (%) |
|---|---:|---:|---:|
| Previous | 83.502 / 83.418 | 33.916 / 35.766 | 75.694 / 76.068 |
| Review visible parts | 83.956 / 83.875 | 48.084 / 49.287 | 79.742 / 79.789 |
| Also estimate available space | 86.733 / 86.597 | 48.084 / 49.287 | 82.272 / 82.266 |

The structural improvement came from shrinking oversized warnings. Estimating available space changed the logical outlines and brought aggregate combined Dice above 80%. Breakfast boxes remain below that combined target. All five structural targets remain open. Nine of 15 product-level targets pass.

## Verification and limitations

We trained the three new networks from scratch for each seed using the existing training images, previously discovered centers and elongated examples. We replayed the whole-area warnings from the previous audit and reused unchanged predictions elsewhere. Both runs matched the prototype on all 341 bag rows. All 1,568 reference areas agreed with the independent audit. A separate evaluator reproduced the aggregate metrics. This was a targeted replay, not an end-to-end rerun of the command below.

The review changed 70 and 67 predictions. None of the previously overlapping defects lost all overlap. The number of damaged bags with overlap remained 27 of 82 in both runs. Total warning area on damaged bags fell from 2,577,796 / 2,328,906 pixels to 183,988 / 166,540. Correctly marked pixels also fell from 41,983 / 38,074 to 22,419 / 19,366 of 148,078. Precision improved at the expense of recall. Mean structural Dice per damaged bag rose from 3.16 / 3.48% to 10.64 / 10.39%.

Across all five products the detector still missed 293 / 288 physical defects and 61 / 63 logical defects. Healthy alarms remained 10 / 14 of 575. Mean combined Dice per defective photo was 45.37 / 45.61%. High pooled Dice does not imply reliable inspection of each product. The previously documented hybrid detector is separate.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --visible-parts "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

The option includes the full audit. The last profile column is the reviewed prediction. The fifth column remains the previous prediction. Each class report shows pooled Dice, mean Dice per defective photo, photos with overlap and healthy alarms.
