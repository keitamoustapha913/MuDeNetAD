# Finding a tear between intact parts

On bag 014 both [previous runs](SITE_SHORT_EXTRA.md) marked an intact shaft and missed the tear between two parts. A network trained to recognize exposed background found the correct point, but in the first run its depth-weighted score was only 44.58 against a healthy maximum of 82.55. In the second run it scored 154.81 against 129.06. A threshold on that score alone was unreliable.

## Two views of the same location

The optional `--opening-review` fits two networks on healthy photos for each training seed.

* The [exterior classifier](normal_parts/site_exterior.py) learns to tell the surroundings from the interior of a recurring enclosure. Multiply its probability by distance from the edge and take the strongest point.
* The [patch network](SITE_RIPPLE.md) learns whether brightness, color, texture and position make sense together. During training it sees both real patches and examples with one group of measurements exchanged between patches.

Multiply the first score by the second network's response at the selected point. Require a larger product than on any healthy validation photo. The opening must lie in the same connected region as the strongest patch response. Keep pixels above one eighth of that peak within this region. Replace an existing warning only if this candidate is smaller and entirely separate. Empty predictions stay empty.

This policy guards against moving a correct warning to a different area. For example, on logical photo 094 a high joint score produced a much larger candidate than the second run's existing warning. The size check preserved the existing prediction. The product, location, cutoff and replacement policy are engineered. We compared several weights and thresholds after inspecting test errors. At one quarter of peak, Dice on 014 was 69.05% and 56.62%. One eighth covered more of the folded material.

## Replay on 341 bags per run

| Measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Correct pixels on bag 014 before | 0 | 0 |
| Correct / predicted pixels after | 954 / 1,235 | 871 / 1,131 |
| Dice on 014 after | 79.50% | 75.87% |
| Structural Dice before | 78.712% | 79.956% |
| Structural Dice after | 79.426% | 80.643% |
| Mean structural Dice per damaged photo | 71.488% | 71.642% |
| Structural misses out of 82 | 4 | 5 |

We refitted both networks and replayed the prior masks. The exterior weights repeated exactly. The largest absolute patch weight difference between fits was below 0.000005. The recovered masks matched the exploratory predictions pixel for pixel. Only 014 changed in each run, so the real-photo gain rests on one development example. Logical and healthy predictions stayed identical.

## Simulated openings

On each of the 60 validation photos, fill a disk in the inner half of the enclosure depth range with pixels sampled from outside the enclosure. Count a success when the joint score clears calibration, the selected point is inside the disk and the patch peak belongs to the same connected region. The healthy originals were used for calibration. This probe measures agreement before comparison with an existing warning. It does not evaluate the accuracy of the final outline.

| Disk radius | Seed 42 | Seed 7 |
|---|---:|---:|
| 5 pixels | 18/20 | 15/20 |
| 10 pixels | 20/20 | 19/20 |
| 15 pixels | 20/20 | 19/20 |

Run `python -m normal_parts.site_opening_review_check "$BAGS"` for the simulation and `python -m unittest tests.test_site_opening_review` for decision tests. Compare the [inventory command](SITE_INVENTORY_TOTALS.md#reproduction) with and without `--opening-review` for the real photos.
