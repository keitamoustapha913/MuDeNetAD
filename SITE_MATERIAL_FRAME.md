# Why did turning the box hide a missing ingredient?

In the [mixture experiment](SITE_MATERIAL_MIXTURE.md), we rotated every breakfast-box photo clockwise by 90 degrees, then trained again. At seed 7 the standalone review lost both missing-ingredient warnings. This happened before the color mixture network got to inspect the compartment.

## Isolating two changes

The material network samples a patch every eight pixels, starting at the first pixel. Turning the photograph changes the sampled sites. It also changes the order in which the training code numbers those sites. Even with the same random seed, a sampled index can refer to a different patch.

We changed the order alone by rotating the grid *after* feature extraction. To change only the sites, we extracted features from turned images and then restored the original grid orientation before training. We matched each original region to its best overlap among the newly discovered regions. Intersection over union (IoU) is the shared area divided by the area covered by either region.

| Seed 7 training change | Fruit IoU | Slice and nut mixture IoU | Cereal IoU |
|---|---:|---:|---:|
| Order only | 99.08% | 93.96% | 95.50% |
| Sampling grid only | 91.06% | 89.70% | 92.08% |
| Both | 96.30% | **0.00%** | 93.24% |

With both changes, the network produced only two usable regions. Neither overlapped the original 656-cell mixture region. Tuning the shortage threshold cannot recover a region the network never examines.

## Choosing an orientation from healthy training photos

The [aligned review](normal_parts/site_material_mixture.py) compares brightness totals across the left and right halves and across the top and bottom halves of the training images. It chooses the quarter turn that puts the brighter side of the stronger contrast on the left. If the best two choices tie, the review abstains. Validation and test photos have no vote.

We apply this single rotation before sampling any patches and reverse it on predicted masks. The rule is engineered and uses no product name or supplied coordinates. It handles a consistent camera rotation of the collection. It does not align individually rotated objects, learn arbitrary angles, or make the whole detector rotation invariant.

## Checking beyond the average compartment

Choosing a consistent direction also changed the original connector views. At seed 7, one healthy connector (100) triggered a 16,692-pixel warning. That one false alarm lowered pooled connector structural Dice from 86.640% to 83.819%.

The connector had shifted relative to the average material region. The color group appeared scarce inside that region. Its measured share was 1.41%, just below the healthy-derived threshold of 1.43%. Counting the same group within the larger area used for the outline gave a share of 15.08%, above the corresponding 4.31% threshold.

The revised review requires the same learned color group to be scarce in both areas. It uses the original network for both measurements and recalibrates the larger area on the same healthy photographs. The outline already allowed three feature cells of movement. We retained that margin after checking one through four cells. All four removed this healthy alarm. Both seed 42 breakfast-box shortages remained visible at each width. These comparisons used test feedback.

## Rotation results

We trained the aligned review twice per seed, once on the original breakfast boxes and once on the turned collection. We compared the full set of proposals before the pipeline suppresses warnings for photos it already marked. After undoing the turn, **all 79 masks matched pixel for pixel**, with no added or dropped proposals. Without neighborhood confirmation, the equivalent comparison matched all 82 proposals. The three dropped by confirmation were already covered by earlier warnings.

| Rotated photo | Previous seed 42 Dice | Previous seed 7 Dice | Aligned seed 42 Dice | Aligned seed 7 Dice |
|---|---:|---:|---:|---:|
| 005 | 89.52% | 0% | 93.10% | 91.98% |
| 006 | 90.94% | 0% | 96.28% | 91.40% |

## Stability across products

We sampled healthy training photos with replacement 1,000 times at the original training size for each product. The held-out healthy validation photos also gave the same orientation when measured independently.

| Product | Counterclockwise turn | Resamples agreeing |
|---|---:|---:|
| Juice bottle | 270° | 1,000 / 1,000 |
| Breakfast box | 0° | 1,000 / 1,000 |
| Screw bag | 90° | 1,000 / 1,000 |
| Splicing connectors | 180° | 1,000 / 1,000 |
| Pushpins | 270° | 1,000 / 1,000 |

We also checked the inputs for all 3,651 training, validation and test photos. For each of the four possible quarter turns we recalculated the orientation from that collection's training images and applied it to every image. All resulting arrays matched the corresponding aligned original pixel for pixel. This verifies the inputs. The separate end-to-end retraining comparison for the mixture review covered breakfast boxes only.

These checks use familiar collections. Other products may be nearly symmetric, or the strongest contrast may come from the background.

## Five-product replay on the original photos

We refitted the aligned review on all five collections. It proposed 79 masks on breakfast boxes, 28 on bottles, 31 on connectors and none on bags or pushpins across both seeds. We applied these proposals only to empty predictions from the [surface depression evaluation](SITE_DEPRESSION.md), reusing its per-photo counts.

With neighborhood confirmation, all 1,568 rows at both seeds matched the preceding mixture pipeline in predicted area, annotated area and overlap. Connector structural Dice returned to 86.640% at seed 7. All 15 pooled targets still pass. The gain is consistency in the rotation diagnostic. The original benchmark scores did not increase.

| Five-product Dice (%) | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical | 90.031 | 89.773 |
| Pooled structural | 87.329 | 86.466 |
| Pooled combined | 89.762 | 89.440 |
| Mean combined per defective photo | 74.690 | 74.137 |

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_material_frame_check "${roots[@]}"
python -m normal_parts.site_material_frame_check --sampling-seed 7 "${roots[1]}"
python -m normal_parts.site_material_mixture_check "${roots[1]}" --aligned --verify-turn
python -m normal_parts.site_material_mixture_check "${roots[3]}" --aligned --core-only
python -m normal_parts.site_material_mixture_check "${roots[3]}" --aligned
python -m normal_parts.site_set_completion_check --material-frame "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

Use `--material-mixture` for the preceding pipeline. The standalone `--verify-turn` check raises an error for any changed mask or decision.
