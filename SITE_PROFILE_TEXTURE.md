# Did the part disappear or did recognition fail?

The [erasure network](SITE_PROFILE_ERASURE.md) could mistake a damaged component for a missing one. A separate rule rejected the warning if a large enough patch of texture remained. The [joint classifier](normal_parts/site_profile_texture.py) learns how to use that texture directly. Its decision no longer depends on the size of the largest remaining patch or a comparison between two detected axes.

## Learning from normal bags

We used the same 163 healthy training bags with reliable contour pairs. The classifier sees two maps. One gives the neural probability of elongated components. The other shows local brightness variation after masking the border and known compact objects. We pool each map in strips along and across the strongest component.

We use each component in turn as the reference. For each of the 326 reference views we train on four situations.

| What we show the classifier | Training target |
|---|---|
| Original maps | Present |
| Both maps dimmed to the total response after deletion | Present |
| Component erased only from the probability map | Present |
| Component erased from both maps | Missing |

The third example simulates a recognition failure. The texture still provides evidence that something is there. We give the missing class the same total training weight as all three controls together. The cutoff is the higher of the largest healthy validation score and the fifth percentile of training deletion scores.

## Validation experiments

Of 60 healthy validation bags, 30 yielded reliable pairs. We used the other 30 for calibration in this check. There are two related reference views for each of the 30 evaluation photos. The cutoff was unchanged when using all 60 for the benchmark.

| Input | Missing alerts out of 60, seed 42 | Seed 7 |
|---|---:|---:|
| Intact maps | 0 | 0 |
| Dimmed complete maps | 0 | 1 |
| Probability erased, texture intact | 0 | 1 |
| Both maps erased | 55 | 55 |

The previous map-only network detected 51 and 47 full deletions. The joint model gave the full deletion a higher score than the matched probability-only deletion in all 60 comparisons per seed. The two versions have different input channels, so their dim controls also differ.

### Editing the photograph before extracting features

For each pair we replaced the other segment with pixels from a background estimated as the per-pixel median of every ninth healthy training photograph, starting with the first. We ran the visibility network and texture extraction again. We kept the original compact object locations and surviving reference axis fixed. The result tests the classifier and feature extraction together. It does not test fresh discovery of the surviving component.

| Image edit | Missing alerts out of 60, seed 42 | Seed 7 |
|---|---:|---:|
| Original | 0 | 0 |
| Replace the outer half of the segment | 0 | 1 |
| Replace the full segment | 47 | 44 |

At both seeds full removal scored above half removal in 59 of 60 comparisons. Full removal scored above the intact image in all 60. The lower sensitivity on edited photos shows that deleting a response from a map is an easier test.

## Real benchmark replay

We refit the classifier and evaluated all 341 bags with cached upstream models and detections. The learned check proposed 12 and 10 reviews. All 22 visibility masks matched the corresponding [previous proposals](SITE_PROFILE_ERASURE.md) pixel for pixel. At seed 7 it skipped 065 and 076, where the underlying pipeline already produced the same area and overlap. Both runs preserved the correction on 082. The resulting five-product estimates remain 91.584 / 91.523% logical, 87.329 / 86.466% structural and 91.161 / 91.016% combined pooled Dice, pending fresh verification.

Without probability-only deletion controls, the joint model also flagged healthy bag 114 at seed 7. We tried four classifier initializations (42, 7, 13 and 91) on each of the two frozen sets of maps. All eight fits proposed a review on 082. With the second set of maps and classifier seed 91, damaged bag 024 crossed the cutoff by 0.07. That failure concerns the classifier before the downstream visibility review. These extra runs changed only the classifier initialization.

The experiment replaces the manual texture decision on this branch. It retains engineered feature extraction, two-component training pairs, compact inventory checks and the previous localization method. We inspected benchmark errors during development. These results do not prove transfer to unseen products or a gain in overall Dice.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and compare with `--profile-erasure`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --profile-texture "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

For the validation checks, select pairs with `extent_dense.teachers` using the training length modes. Use `site_profile_texture.examples` to generate both channels, `dropout` for the recognition failure, and `site_profile_erasure.dim` for the matched dim control. For photograph edits, draw a line mask of thickness `round(2 * scale)` from the segment midpoint or start to the tip, using rounded coordinates. Replace the masked pixels with the median background before recomputing both channels. Use the same reference origin as `site_profile_erasure.examples`.
