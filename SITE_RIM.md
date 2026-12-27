# Distinguishing a broken rim from an extra part

After the [foreign object checks](SITE_FRAGMENT.md), the detector still missed 16 and 17 of 82 damaged bags completely. Several failures were concentrated on partially broken components. A model that checks the overall inventory can recognize the part and still overlook a missing piece.

## What the networks learn

The [recurring part search](MOTIF_DAMAGE.md) discovers four compact parts on healthy bags. A network learns to distinguish two groups by rewarding stable counts across training photos. It finds two of each on 59 of 60 validation photos. A surplus of a familiar type calls for marking the candidates of that type. A visually unfamiliar extra part needs stronger matching evidence before it gets its own warning.

For damage, imagine walking around a washer and recording how its brightness changes from the center to the outside. The normal profile gives the location of the bright rim. We erase sections of normal profiles and train a convolutional network to identify the missing angles. To replace a warning we require a recognizable part, unusually strong network evidence and a continuous low-contrast gap longer than any in healthy validation. The existing safeguards on the fraction missing and the size of earlier warnings still apply.

When there is no warning, a [second model](SHAPE_ALARM.md) checks for local deformation and obstruction. It trains on normal patches warped in random directions. A separate brightness check compares an opening with the openings in similar normal parts.

These checks use the same mobile route as the previous stage. The training objectives learn from healthy images. The radial sampling, synthetic damage, calibration rules and precedence remain engineered.

## Screw-bag comparison

Pairs show seeds 42 and 7. Mean structural Dice gives each damaged photo equal weight.

| Experiment | Logical Dice | Structural Dice | Mean structural Dice | Structural misses |
|---|---:|---:|---:|---:|
| Previous | 84.30 / 84.30 | 79.12 / 76.66 | 61.76 / 61.36 | 16 / 17 |
| Neural gap score alone | 68.96 / 68.98 | 79.56 / 77.13 | 66.84 / 65.68 | 10 / 12 |
| Require supporting gap and part evidence | 84.30 / 84.30 | 80.42 / 77.85 | 69.05 / 68.84 | 8 / 9 |
| Inventory check alone | 84.49 / 84.49 | 79.19 / 77.33 | 61.85 / 61.92 | 16 / 17 |
| Deformation and obstruction alone | 84.30 / 84.30 | 79.27 / 76.81 | 63.66 / 63.28 | 14 / 15 |
| All checks, only fill empty masks for gaps | 84.49 / 84.49 | 80.10 / 78.31 | 69.50 / 70.56 | 8 / 8 |
| All checks, allow confirmed gap corrections | **84.49 / 84.49** | **80.65 / 78.68** | **71.04 / 71.31** | **6 / 7** |

On 029 both previous predictions covered 1,366 pixels and missed the defect completely. Both replacements covered 141 of 216 marked pixels in a 150-pixel warning. The deformation check recovered 192 and 186 of 204 marked pixels on 033. The obstruction check found 359 of 364 on 071. A remaining failure on 039 illustrates the cost of predicting the missing section alone. The annotation covers the whole damaged part and coverage fell from 920 and 877 pixels to 288 and 318.

The final checks kept the 9 and 12 false alarms on healthy bags. Logical misses remained at 6 and 5, while mean logical Dice improved from 66.10% and 66.92% to 68.60% and 69.43%. The other four products were unchanged. Both runs still clear 14 of 15 pooled thresholds. Benchmark review informed these decisions and does not establish performance on unseen collections.

Healthy bags contributed 5,663 and 13,725 falsely highlighted pixels. Damaged bags contributed 52,726 and 54,007 missed or falsely highlighted pixels. The difference between runs therefore comes mainly from false alarms on healthy bags.

## Reproduction

Run `python -m normal_parts.site_rim_results` for the comparisons and `python -m unittest tests.test_site_rim` for the decision tests. The live entry point is `normal_parts.site_rim.inspect` after the fragment stage. Run `python -m normal_parts.site_rim_check BAG_ROOT` to refit both models for each seed and compare the results with the stored archives.

Fresh inventory and gap fits reproduced all 341 candidate records and calibration values per seed. The shape and obstruction records were generated from fresh fits for both seeds. The seed 42 records also matched the earlier independent shape archive exactly.
