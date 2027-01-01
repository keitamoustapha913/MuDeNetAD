# Learning small surface defects on repeated items

The [earlier appearance comparison](SHARED_INTERIORS.md) missed every damaged pixel on 41 and 46 of 90 breakfast boxes. Several misses were cuts, dents or exposed flesh on fruit. These changes occupied a small area within a compartment where healthy pieces naturally vary in color and position. We tested whether learning synthetic changes on individual pieces could recover some misses.

## Training on healthy pieces

The [surface network](normal_parts/shared_scars.py) reuses the [inventory detector](SHARED_PORTIONS.md). It finds repeated items in a learned region with stable counts. Each crop is centered on a detected item and spans twice the typical radius. The model sees 288 crops from 96 healthy training images. It receives no product names, fruit coordinates or real defect annotations.

We create irregular patches by perturbing an ellipse, shifting the underlying texture and changing its color and brightness. The generated patch supplies the training target. A five-layer convolutional network receives color and local contrast at 80 by 80 pixels. We train for 250 batches of 12 edits and predict a 40 by 40 probability map.

Healthy items sometimes triggered strong responses around their edges. We compare four versions, each calibrated against its own largest response on 62 healthy validation images.

- **Peak** uses the original view.
- **Rotated** averages predictions made in four quarter-turn orientations, aligned back to the original view.
- **Center** reduces confidence near the edge of a single view.
- **Complete** combines averaging and edge weighting.

Only previously empty predictions can change. A score must exceed the healthy limit. Connected pixels above half that limit extend the outline around strong responses. The synthetic edits, distance weighting and thresholds are engineered. Tests on these photographs informed development, so the results are retrospective.

## Results

Pairs show seeds 42 and 7. A hit means at least one correctly highlighted pixel.

| Method | Structural Dice | Mean Dice per damaged photo | Hits out of 90 | Healthy alarms out of 102 |
|---|---:|---:|---:|---:|
| Prior | 87.544 / 86.945% | 41.945 / 38.180% | 49 / 44 | 1 / 3 |
| Peak | 87.546 / 87.042% | 45.525 / 39.791% | 54 / 46 | 4 / 4 |
| Rotated | 87.544 / 86.921% | 41.945 / 39.683% | 49 / 46 | 1 / 6 |
| Center | 87.538 / 87.049% | 45.406 / 39.749% | 54 / 46 | 4 / 3 |
| Complete | 87.678 / 87.043% | 44.713 / 39.666% | 53 / 46 | 1 / 3 |

Combining both changes recovered four and two missed photos with no added healthy alarms. Neither control achieved that in both runs. The single view recovered one more photo in seed 42 but flagged three additional healthy boxes. The second run slightly favored edge weighting alone on pooled structural Dice. Logical scores were unchanged with the combined method. Complete misses still account for 37 and 44 of 90 damaged photos. This check can only help when an item is located and the prior prediction is empty.

## Reproduction

The [report](normal_parts/shared_scars_report.py) checks for recurring sets in all five healthy collections. Only breakfast boxes qualify. It retrains the prior inspector and compares its metrics to the [previous report](SHARED_CORNER.md) before evaluating the new method on all 275 box photos. Other products retain their archived scores. Column four of active rows counts training crops.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_scars_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_scars_42.txt) · [Seed 7 report](shared_scars_7.txt)
