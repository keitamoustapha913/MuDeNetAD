# Why do healthy pushpins trigger appearance warnings?

The [regional detector](CONTEXT_REGION.md) warned on 37 and 43 of 138 healthy pushpin photographs. We checked two possible causes. These are retrospective diagnostics on the standalone appearance model. They do not change the hybrid inspector.

## Do channel shifts explain the alarms?

For each working image we measured the mean and standard deviation of each color channel. For example, the average green value rose from 43.61 in training to 44.73 in validation and 45.31 in healthy test photos. The standard deviation of those photo means was 0.84, 0.35 and 1.02 respectively. Healthy test images vary more than the validation photos on this measure.

We refit both seeds after standardizing each channel in every photo to a mean of 100 and standard deviation of 40, with a floor of one on the input standard deviation. This test preserves local contrast while suppressing global channel shifts.

| Rule | Healthy alarms at seeds 42 / 7 | Structural Dice | Logical Dice |
|---|---:|---:|---:|
| Original peak | 28 / 25 | 3.87 / 4.48% | 0.00 / 0.26% |
| Standardized peak | 34 / 16 | 2.93 / 5.84% | 9.43 / 8.57% |
| Original region | 37 / 43 | 2.99 / 2.99% | 0.57 / 1.17% |
| Standardized region | 51 / 31 | 2.28 / 3.66% | 13.32 / 14.63% |

Logical overlap increased at both seeds. The effect on healthy alarms changed direction between seeds. Global color adjustment alone was unreliable.

## Does a larger calibration sample solve it?

We reserved every fifth sorted training photograph, starting with the first. The same network fitted on the remaining 297 normal photos scored both calibration sets without channel standardization. The original 69 validation photos were compared with the same 69 plus 75 reserved healthy photos. The matched baseline differs from the full training experiment above.

| Rule | Healthy alarms | Structural photos touched out of 81 | Structural Dice |
|---|---:|---:|---:|
| Peak, 69 photos | 39 / 32 | 32 / 28 | 3.69 / 3.98% |
| Peak, 144 photos | 31 / 32 | 30 / 28 | 3.91 / 3.78% |
| Region, 69 photos | 53 / 47 | 31 / 31 | 3.18 / 3.25% |
| Region, 144 photos | 47 / 45 | 30 / 29 | 3.07 / 3.16% |

The larger sample reduced regional false alarms at the cost of fewer physical overlaps at both seeds. Neither intervention established the cause of the poor localization. The whole-image appearance network still lacks explicit evidence about individual pin identities and positions. Comparing appearance within learned component coordinates is a more promising next experiment than another global threshold change.

## Reproduce

Use the environment and preprocessed photos from [the five collection guide](LIVE_INVENTORY.md). The audits print logical and structural overlap counts, healthy alarms, pooled logical Dice, pooled and mean structural Dice and pooled combined Dice after the method columns.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m context_exposure .artifacts/five/pushpins | cmp - context_exposure_results.txt
python -B -m context_holdout .artifacts/five/pushpins | cmp - context_holdout_results.txt
python -B -m context_exposure_audit
python -B -m context_holdout_audit
python -B -m unittest tests.test_context_density tests.test_context_region tests.test_context_exposure
```
