# Can one network recognize damage across five products?

The [position check](TILE_EXPECTATION.md) recovered connector 044 but incorrectly flagged 15 good products. Requiring a second local appearance alarm from [dense rescue](DENSE_RESCUE.md) still left five healthy alerts on the seed 42 baseline. These two methods make some of the same mistakes.

We trained a shared classifier on the eight strongest local peaks per normal training photo. Each photo is left out of its own mean and variance. Each 11×11 tile patch supplies the observed colors, normal means and spreads, and signed standardized differences. A synthetic color change at the same peak supplies a positive example. One network per seed learns from all five collections together. Neither sees product names or coordinates.

For each product, the largest score on normal validation images sets the threshold. The score multiplies the position response by the network probability. The two-network version calibrates the smaller of the two scores separately. Connected regions grow on the original position response above its validation 99.5th percentile.

## Replaying only empty predictions

We recorded proposals for the union of 593 empty predictions from two baseline runs. The table uses the [integrated seed 7 evaluation](PAIRED_LIVE.md) and keeps all its nonempty masks intact.

| Method | Physical photos with overlap | Healthy alerts | Structural pooled Dice | Pooled targets passed |
|---|---:|---:|---:|---:|
| Integrated inspector | 413/432 | 0 | 88.60% | 15/15 |
| Position | 414/432 | 15 | 87.85% | 14/15 |
| Network 42 | 414/432 | 10 | 88.20% | 14/15 |
| Network 7 | 414/432 | 11 | 88.24% | 13/15 |
| Smaller of both scores | 414/432 | 11 | 88.18% | 13/15 |

All four variants recovered the same connector, covering 412 of 438 annotated pixels with 783 predicted. The network reduced the number of healthy alarms relative to the position control. The remaining false positives outweighed that gain in pooled Dice. The integrated inspector remains unchanged.

## Reproduce

Use the five directories in the [inventory setup](LIVE_INVENTORY.md). The checker sorts paths before fitting. The audit checks the requested empty keys and counts the effect of replacing empty masks on all 1,568 photographs.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m peak_discriminator_check "${roots[@]}" | cmp - peak_discriminator_results.txt
python -B -m peak_discriminator_audit peak_discriminator_results.txt paired_fresh_7.txt
```
