# Which way does an overlapping part point?

The [regional material check](SITE_MATERIAL_PRESENCE.md) left four logical misses in each run, all on screw bags. The detector could find a head but follow another screw or stop before reaching its own shaft. Changing the outline width would leave the warning on the wrong side of the part.

## Two views of the same pair

The [direction review](normal_parts/site_direction_review.py) starts from the [partner model](SITE_SPAN_PARTNER.md). Healthy examples supplied typical lengths near 57 and 85 aligned samples, a tolerance of seven samples and the normal relationship between lengths. We reuse the [aligned appearance model](normal_parts/site_twin.py) to learn the head extent, shaft width and a short versus long classifier. We require two credible detections and no strong third one.

* **Full view.** On 022 and 037 one initial measurement stopped close to the head. Search all directions for the best match to either full template. Require both the endpoint network and the length classifier to identify two short parts. Either could be the one that should be long, so mark both possible extensions.
* **Partial view.** On 094 and 110 the initial axis followed the neighboring screw. Use the [short visible section](SITE_SHORTFALL.md) to choose a direction, excluding directions that cross the other head. Require that the new direction turns more than 90 degrees, that the visible shaft ends before the normal short range and that the partner has a normal long length. Mark only the missing section of the short part.

In both cases we compare the partner network's continuous prediction with the closest learned length. We reject large extrapolations. The selected method snaps the prediction to the nearest learned length. The review can replace a nonempty prediction, so other simultaneous defects could be lost.

## Results

Pairs show seeds 42 and 7. Mean logical Dice gives each of the 137 logically defective bags equal weight.

| Method | Pooled logical Dice (%) | Mean logical Dice (%) | Complete misses |
|---|---:|---:|---:|
| Incoming | 95.468 / 95.276 | 75.512 / 75.884 | 4 / 4 |
| Full view only | 95.532 / 95.335 | 76.773 / 77.114 | 2 / 2 |
| Partial view only | 95.489 / 95.293 | 76.854 / 77.208 | 2 / 2 |
| Both with continuous predictions | 95.552 / 95.350 | 78.096 / 78.400 | 0 / 0 |
| Both with nearest learned length | 95.553 / 95.352 | 78.115 / 78.438 | 0 / 0 |

Only the four previously missed bags changed in each run. Individual Dice reached 84.88 / 81.46% on 022, 87.91 / 87.03% on 037, 90.05 / 87.55% on 094 and 93.79 / 93.79% on 110. Neither review triggered on the 60 healthy validation photos. These photos also contributed to the upstream model.

Across all five products the final predictions overlapped all 561 logical cases. Only 401 and 385 scored above 80% individually. Eleven per run remained below 50%. Mean logical Dice rose from 83.568 / 83.160% to 84.204 / 83.783%. The counts of healthy alarms and structural misses were unchanged.

We rotated each of the four recovered photos through three additional quarter turns, applied the review alone and reversed each rotation. The new proposal overlapped the defect in 23 of 24 checks across both seeds. On 094 at 270 degrees counterclockwise the first run failed to recover the defect. These are transformed copies of four development examples.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --direction-review
python -m unittest discover -s tests -p test_site_direction_review.py
```

Only screw bags supplied the required paired inventory model. The same test photographs informed the choice of direction checks. The two-part assumption, decision rules and rectangular extensions remain engineered. The results are retrospective.

We reused upstream predictions and paired models, refitted the aligned short versus long classifier and reloaded all 341 bag photos. All four corrected counts matched the exploratory run at each seed. We checked class order, annotated areas and overlap bounds for all five methods across 1,568 photographs per seed.
