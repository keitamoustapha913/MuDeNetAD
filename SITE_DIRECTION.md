# Which end should have the missing head?

The [previous detector](SITE_CREASE.md) marked both ends of a threaded shaft on bags 030 and 037. On each photo only one end should have a head. The two photos accounted for 4,041 incorrectly included or excluded pixels in each run. The [earlier direction model](SITE_ROD.md) left these ambiguous warnings unresolved.

## Learning from complete parts

The existing mobile part detector found two common lengths. We used its automatically oriented pairs from every third healthy training photo (108 pairs) and the healthy validation set (58 pairs). The median brightness profile at the wider end fell sharply at 26 pixels. We used that distance to skip the head when sampling the shaft.

The network compares short strips of the shaft. Average across the shaft, then sort six adjacent brightness measurements so their order within a thread matters less. Move the window inward one pixel at a time for six positions. Train a shared neural scorer to give the head side a higher score than the opposite tip. The validation comparison uses orientation inferred from intact parts. These are proxy labels, and residual brightness from the intact head could still influence the comparison.

At inspection, the existing pair of circular warnings supplies two possible positions. Locate the start of visible material from the strongest brightness rise at each end. Average the six window scores and select the higher scoring side. Project a rectangle from the measured edge using the estimated head length and the existing component scale.

## Controls and limitations

The simple mean across the same windows agreed with 45 of 58 healthy validation pairs. The learned score agreed with 53 and 54 in seeds 42 and 7. Reversing the inputs reversed the scores on the validation pairs and the two damaged examples. An earlier version using ordered windows scored 57 of 58 on healthy pairs but chose the wrong end on at least one damaged bag per seed. The decision to sort was informed by these benchmark failures. This is retrospective development.

On the two damaged bags, the simple mean and network both selected the correct side. These photos therefore provide no evidence that the neural score improves on the mean for real missing heads. The two-disk trigger, sampling windows, validation requirement of 80% agreement and rectangular projection remain engineered.

| Screw-bag replay | Structural Dice (%) | Mean per damaged bag (%) |
|---|---:|---:|
| Previous | 84.31 / 84.93 | 79.41 / 80.23 |
| Mean brightness, one disk | 85.03 / 85.67 | 79.96 / 80.79 |
| Neural ranking, one disk | 85.03 / 85.67 | 79.96 / 80.79 |
| Neural ranking, projected extent | **85.15 / 85.78** | **80.11 / 80.93** |

On 030 Dice rose from 54.12% to 77.89%, slightly below the single disk's 79.16%. On 037 it rose from 42.98% to 76.81%, above the single disk's 63.50%. No other masks changed. Healthy alarms stayed at four and two. Complete physical misses stayed at two and one of 82.

Both seeds passed all 15 pooled thresholds in the five-product replay. The structural result is fragile. Removing one photo at a time from the 82 damaged and 122 healthy bags caused the score to fall to 85% or below in eight cases in seed 42 and one in seed 7. The respective minima were 84.16% and 84.84%.

## Reproduction

Refitting on the same extracted pairs reproduced all three masks on every bag for both seeds. The replay used cached upstream predictions and carried forward counts for the other four products. The fresh five-product run is recorded below. Independent evaluation on new products and photos is still needed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --direction
python -m unittest tests.test_site_direction
```

Compare `crease_bridge`, `direction_mean`, `direction_rank` and `direction_extent`.

To reproduce the sensitivity check with the dictionary returned by `run(roots, direction=True)`, remove one row at a time without retraining. The three stored counts are annotated pixels, overlapping pixels and predicted pixels.

```python
import numpy as np
from normal_parts.five_product_audit import audit

for seed in (42, 7):
    data = records[seed, "direction_extent"]
    passed = sum(row[-1] for name, _, row in audit(data) if name != "all")
    bags = data["screw_bag"]
    counts = np.array([v for k, v in bags.items() if not k.startswith("logical_anomalies/")])
    truth, hit, predicted = (counts.sum(axis=0) - counts).T
    dice = 200 * hit / (truth + predicted)
    print(seed, passed, dice.min(), (dice <= 85).sum())
```

## Five-product verification

A fresh run at de709e2 retrained all stages through direction_extent on both seeds and scored all 1,568 photographs per seed. The three counts per photograph matched the earlier replay exactly. Both runs passed all 15 pooled thresholds. This verifies reproducibility through this stage on the development data. It does not cover subsequent stages or demonstrate generalization.

The following SHA-256 digests cover the dictionary of product, photo and counts serialized with Python json.dumps using sort_keys=True and default separators, then encoded as UTF-8.

| Seed | Fresh and replay digest |
|---|---|
| 42 | `1b3e3df0af68f73daeb6df7253e0ce182e6345b69b966a2c9d4e66f0aef7bcbe` |
| 7 | `8b8d2d2c79af5ef3b956d9c33750b6571147ddc2cd9efb368ba6da8e9d2acb62` |
