# Can the detector learn when a part is absent?

The [single-part review](SITE_SINGLE_PROFILE.md) corrected screw bag 082 by checking whether two detections traced the same object. The new [erasure network](normal_parts/site_profile_erasure.py) replaces that comparison and the minimum remaining neural area rule. It sees a map of likely elongated components and the direction of the strongest one. It never sees the second detection.

## Generating examples without real defects

The visibility network assigns each small image region a probability of belonging to an elongated object. We used 163 healthy training images where the existing contour method discovered two reliable segments. Taking each one as a reference gave 326 examples.

For each reference we kept the complete map and made two changes separately.

* We hid the other component by removing probability along its segment.
* We dimmed the entire intact map until its total probability matched the edited map. The locations and proportions remained unchanged.

The dimmed examples matter because an image with weaker reflections can have a lower total response even when both objects are present. We label intact and dimmed maps as complete and the erased map as incomplete.

We add up the probability in strips along and across the reference axis. The strip width is a quarter of the scale estimated from healthy contours. A small neural classifier learns to distinguish the three inputs using a binary loss with equal weight for complete and incomplete examples. At inference it requires a score above both the healthy validation maximum and the fifth percentile of synthetic deletion scores. It abstains if the median deletion score does not clear the threshold.

## Does the network just measure brightness?

The 60 healthy validation photos yielded 30 with reliable pairs. We generated 60 reference views from these 30 photos and calibrated on the other 30. These were edits of the probability maps. We did not remove objects from photographs or rerun the visibility model on edited photographs. The two views of a photo are related.

| Held-out map test | Seed 42 | Seed 7 |
|---|---:|---:|
| Erased component flagged | 51/60 | 47/60 |
| Intact map flagged | 0/60 | 0/60 |
| Equally dim complete map flagged | 0/60 | 0/60 |
| Erasure scored higher than its matched dim control | 60/60 | 60/60 |

A total-area threshold set at the healthy minimum flagged 60 and 41 erasures. It also flagged the same number of matched dim examples. This control cannot distinguish two maps with equal totals. The network used spatial information, although it still missed 9 and 13 erasures at its chosen cutoff.

For this check use `extent_dense.teachers` with the training length modes on the validation collection. For photos with a pair, call `site_profile_erasure.examples` using the two contour segments, then `dim` on those returned rows. Score the remaining validation photos using the detector's strongest segment. The training score floors of 5.299 and 4.759 exceeded the maximum validation scores in both the split and full calibration.

## What happened on real bags?

We replayed all 341 bags using cached component maps and detector measurements, retraining the erasure classifier separately for each seed. The classifier alone flagged 12 and 15 photos. Seed 7 included a short screw and a damaged screw. We kept the independent check for remaining texture after excluding the strongest segment and compact components. That check and the compact inventory constraints left the same 12 candidates at both seeds.

The previous rule proposed seven reviews per seed. All 14 shared proposals produced identical visibility masks. The additional ten proposals had the same area and overlap as the previous pipeline's existing predictions. The new review preserved the correction on 082 and left the small warning on 110 alone. There is **no further Dice gain** over the single-part replay. Its five-product estimates remain 91.584 / 91.523% pooled logical Dice, 87.329 / 86.466% structural Dice and 91.161 / 91.016% combined Dice, pending fresh verification.

The method still assumes two elongated components, uses a measured reference axis and relies on an engineered texture check. Benchmark errors informed the choice of controls and score floor. The experiment removes one hand-written relationship check. It does not show generalization to a new product.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and compare against `--single-profile`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --profile-erasure "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```
