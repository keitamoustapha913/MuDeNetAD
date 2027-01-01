# Calibrating unusual patches by position

The [normal peak analysis](RELATION_MINING.md) found that validation failed to represent a recurring response on healthy bags. Instead of excluding part of the image, the [position model](relation_location.py) estimates how strong a normal response can be near every position. It keeps both shared neural fits unchanged.

For each product, we sample 64 good training photographs and compute the strongest smoothed neural response within nine grid steps of each position. This corresponds to the outer context radius, about 27 pixels in the inspection image. We compare three ways of scoring a query.

- The original score uses the response directly.
- The residual subtracts the highest nearby normal response across the sample.
- The standardized score subtracts the average nearby peak and divides by one plus its standard deviation.

Each method selects its own eight strongest local maxima and uses a separate cutoff from healthy validation photographs. We check the original peaks, alarm counts and thresholds against the [previous experiment](TEXTURE_RELATION.md). The position statistics can include normal images used to train the neural models. The same algorithm and sample count apply to all five collections.

## Reproduction

Use the ordered [product roots](LIVE_INVENTORY.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m relation_location_check "${roots[@]}" | cmp - relation_location_results.txt
python -B -m texture_candidates_report relation_location_results.txt
python -B -m unittest tests.test_relation_location tests.test_relation_mining tests.test_texture_relation tests.test_texture_candidates
```

## Results

The [results](relation_location_results.txt) cover 575 healthy photographs and the union of 18 damaged photographs with empty predictions. Each pair reports seeds 42 and 7.

| Score | Healthy bag alarms | All healthy alarms | Damaged photographs with a correct top-eight candidate |
|---|---:|---:|---:|
| Original | 43 / 41 | 53 / 51 | 3 / 5 |
| Residual | 10 / 14 | 20 / 20 | 1 / 1 |
| Standardized | 19 / 20 | 26 / 24 | 3 / 3 |

Both corrections reduced false alarms at both seeds. Both retained connector 044 as the top response on that image, but no correct candidate exceeded its calibrated cutoff. No method located any of the five missed bag defects among the top eight. Learning an allowance for recurring high responses helps with false alarms and leaves the problem of recognizing real damage unresolved. Neither variant is enabled.
