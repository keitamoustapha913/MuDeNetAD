# When a damaged part still counts

The [previous inventory review](SITE_ERASED_INVENTORY.md) marked more than 50,000 pixels on 15 / 11 of the 82 damaged bags. The compact inventory caused 14 / 9 of those warnings. In 13 / 7 cases it counted only three small parts. The other cases had four candidates with an unexpected mix of types. A small break could therefore turn into a warning over almost the whole photograph.

## Learning on partially covered examples

The [new review](normal_parts/site_inventory_damage.py) starts from the same learned contrast pattern and expected count. It receives 24 by 24 grayscale crops. On approximately half of each training batch we replace a randomly oriented section with pixels from a lower-ranked candidate. The original presence label stays the same. A convolutional network learns both presence and a 12 by 12 map of the replaced area on positive crops. A control sees the same sampled crops without replacement and learns only presence.

Both models use the 95th percentile of the first surplus candidate score on healthy validation images. Both recovered the expected count on 57 of 60 validation photos at each seed. The cutoff is deliberately more permissive than the earlier midpoint. As a result, a comparison with the incoming detector changes both model and calibration.

The type network learns labels from the earlier inventory classifier on healthy sets with the expected type mix. We trained it with and without partial coverage. Both recovered the expected split on the first four proposals in 58 of 60 validation images per seed. The validation data supplied calibration and are not an independent test.

## What changes during inspection?

Only a whole-region warning from the compact inventory is eligible. If the new detector finds the expected number of candidates, we check the learned type counts. In the last variant, an average damage score above one third on a candidate also permits a local warning despite a type mismatch. This threshold was chosen during retrospective development. A damaged part can be difficult to classify, and this exception can also hide a genuine type error.

For a local warning we choose the active crop with the highest mean damage score and project its map back into the image. Values above 0.5 mark pixels. A crop can yield an empty map. This review does not search for damage in previously unmarked photos.

## Results across 341 bags

Pairs give seeds 42 and 7. Pooled Dice includes healthy false positives. The first three alternatives after the baseline reconsider shortages only. The type checks also reconsider incorrect mixtures.

| Review | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per damaged photo |
|---|---:|---:|---:|---:|
| Incoming | 88.816 / 84.393% | 2.120 / 3.161% | 76.183 / 75.261% | 2.694 / 2.905% |
| Intact training, whole crop | 86.953 / 83.483% | 4.932 / 4.856% | 82.069 / 77.669% | 7.545 / 5.266% |
| Partial training, whole crop | 86.079 / 84.393% | 5.699 / 6.210% | 82.009 / 79.988% | 7.956 / 5.669% |
| Partial training, predicted pixels | 86.059 / 84.393% | 5.449 / 6.105% | 82.052 / 80.020% | 10.156 / 6.677% |
| Check types learned on intact crops | 87.968 / 84.393% | 4.801 / 5.433% | 83.141 / 79.279% | 9.655 / 6.697% |
| Check types learned on covered crops | 89.701 / 84.393% | 4.767 / 4.841% | 83.966 / 78.581% | 8.686 / 5.953% |
| Also allow severe damage | 89.701 / 84.393% | 7.708 / 8.562% | 86.388 / 81.466% | 10.498 / 7.815% |

The final review reduced large structural warnings to two per seed. On damaged photo 023 the first run reduced a 155,904-pixel warning to 605 pixels, covering 219 of 220 annotated pixels. On photo 074 the second run replaced a 149,600-pixel warning with 723 pixels that missed all 471 annotated pixels. Correct overlap on damaged photos changed from 24 / 22 to 24 / 21. Logical overlaps stayed at 85 / 84 of 137. Healthy alarms stayed at five of 122. The first run reduced a healthy warning from 148,964 pixels to three. This explains the higher pooled logical score despite unchanged logical coverage.

Mean combined Dice per defective photo reached 33.231 / 31.007%. Large logical masks dominate the pooled result. The urgent remaining limitation is recognizing physical damage outside the selected inventory warnings. The standalone model still uses engineered candidate generation and selection rules. Only screw bags passed the length discovery check across five collections. The [full hybrid detector](FIVE_PRODUCT_PROGRESS.md) is unchanged.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the vision environment. Columns follow the table. The output arrays give pooled Dice, mean Dice, overlap count and healthy alarms.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_erased_inventory --damage "${roots[@]}"
python -m unittest tests.test_site_inventory_damage tests.test_site_erased_inventory tests.test_site_length_masks tests.test_site_contrast_inventory tests.test_peak_set tests.test_site_mobile_material
```

## What limits further improvement?

The final prediction was empty on 52 / 60 damaged photos, containing 88,114 / 96,130 of the 148,078 annotated structural pixels. Imagine perfect predictions on every other damaged photo and zero healthy alarms. Keeping those empty predictions caps structural Dice at 57.646 / 51.941%. The command calculates this ceiling by dividing twice the reachable area by the sum of reachable and total area. Reaching 85% requires a detector that can independently initiate new warnings.

A fresh full fit reproduced the final scores in both runs. The intact control initially used the midpoint cutoff. We refit that control using the same surplus percentile as the partial model for the table above. A separate refit of the finalized review on cached candidate crops reproduced all seven columns of predicted area, annotation area and overlap for every test bag at both seeds.
