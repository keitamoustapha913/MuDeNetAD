# What should a patch look like near a moving component?

After the [material order check](SITE_INTERLEAVING.md), a 499-pixel defect on breakfast box 021 still triggered an 81,984-pixel warning. The three detected fruits had the expected mix. This suggested a local appearance problem. Color alone is ambiguous here. Orange peel can be perfectly normal near the center of an orange and unusual on the tray beside it.

## Learning context

For every sampled patch we use the [texture measurements](SITE_TILE_TEXTURE.md), the distance to the nearest learned center in units of its radius and the [neural type probability](SITE_ASSORTMENT.md) at that center. We sample 512 locations from each of 351 healthy training boxes. The network distinguishes real measurements from two kinds of artificial examples. Half pair measurements with shuffled contexts and half add noise to whitened measurements. No fruit names or fixed center coordinates enter the model.

We use 62 healthy validation boxes to measure score percentiles, maximum score and largest connected patch above the 99.9th percentile. The review runs when the expected number of landmarks is present in the learned region and the predicted type counts agree with the healthy inventory.

* Keep partial warnings and preserve predictions outside the region. Leave a broad change alone if more than half of the review area exceeds the 99.9th percentile.
* For a full-region warning, retain patches above the 99th percentile if there is a peak above the 99.9th percentile. Otherwise use the wider 95th percentile outline.
* For an empty prediction, require both a larger connected patch and a higher peak than observed during validation. Outline the largest patch above the 99th percentile.

The cutoffs, training perturbations and decision rules are design choices. We evaluated alternatives after examining benchmark errors. Only the breakfast boxes qualified for this review. A blind evaluation and transfer to new products remain open.

## Breakfast-box comparison

Pairs show seeds 42 and 7. Pooled Dice includes healthy alarms. The per-photo column averages over 90 damaged boxes.

| Method | Logical Dice (%) | Structural Dice (%) | Mean structural per photo (%) | Combined Dice (%) | Physical misses | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 83.87 / 82.85 | 68.23 / 70.22 | 31.39 / 31.45 | 80.32 / 80.02 | 42 / 44 | 6 / 5 |
| Wide outline | 84.57 / 83.53 | 78.53 / 79.61 | 33.60 / 32.74 | 83.47 / 82.74 | 42 / 44 | 6 / 5 |
| Narrow at strong peaks | 84.57 / 83.53 | 78.64 / 79.82 | 34.20 / 33.45 | 83.51 / 82.79 | 42 / 44 | 6 / 5 |
| Add warnings by area | 84.56 / 83.53 | 78.70 / 79.90 | 35.99 / 34.27 | 83.54 / 82.81 | 40 / 43 | 7 / 5 |
| Require area and peak | 84.57 / 83.53 | 78.78 / 79.90 | 35.99 / 34.27 | 83.55 / 82.81 | 40 / 43 | 6 / 5 |

On 021 the final warning covered 768 and 592 pixels, including 477 and 404 marked pixels. On 073 only 127 of 1,043 marked pixels remained in both runs. Healthy box 044 still triggered a warning, but its area shrank from 81,984 to 3,280 and 5,824 pixels. That accounts for the pooled logical improvement. No logical prediction changed in the final option. Requiring a peak also lost a recovery on logical box 044 in the first run compared with the area-only rule.

Dropping each box once gave worst combined Dice of 83.16% and 82.40%. Both stayed above 80% in all 275 trials. Mean combined Dice per defective box was 55.69% and 54.23%.

## Five-product standalone results

Logical Dice reached 89.69% and 89.40%, structural Dice 67.45% and 66.75%, and combined Dice 87.57% and 87.21%. Both runs missed 210 of 432 damaged photos. The other four collections retained their previous counts.

## Verification

We refit both networks and compared direct inference against the original fits with cached landmark detections and score maps. All four mask options agreed pixel for pixel on 275 photos per seed. The shared trainer also reproduced the original unconditioned weights on a fixed synthetic feature sample per seed. The full pipeline command follows.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --radial
python -m unittest tests.test_site_radial_texture
```
