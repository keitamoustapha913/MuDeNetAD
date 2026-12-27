# What if the best direction points away from the screw?

On bag 016 the two screws lie close together. The [earlier alignment](SITE_STEM.md) chose a direction of 294 degrees for one of them. The neural endpoint model found almost no shaft along that direction. A slightly weaker match near 144 degrees explained a full shaft.

## Two reasons to revisit a length warning

We reuse the centers, rotation template and neural endpoint model learned from healthy bags. In these aligned views, the two usual lengths were 54 and 80 samples for seed 42, and 55 and 80 for seed 7. Both models learned a tolerance of six samples.

1. If an estimate falls outside the endpoint model's usable range, inspect up to twelve positively scored directions in order of template similarity. Use the first estimate within tolerance of either learned length. If the two measurements still imply an incompatible pair, project the disputed intervals back to the photo.
2. If both estimates fall below the normal short range but remain measurable, project both possible missing intervals. Earlier decisions sometimes kept a less accurate direction even when both estimates supported a shortage.

We only revise existing warnings. The first experiment reconsidered extremely short estimates and accepted any value between the outer limits. In seed 7 the other estimate on bag 016 was 96, above the normal long range. We now reconsider both implausibly short and implausibly long estimates. The 35% lower cutoff comes from the existing endpoint model. The number of directions and review rules are manual choices.

## A failed correction

On damaged bag 031 in seed 7 the unrestricted retry reduced correct overlap from 791 pixels to two. Pooled structural Dice on bags dropped from 85.37% to 84.49%. We now require the incoming warning to match the original length and inventory predictions before retrying a failed direction, and reject strong evidence of an extra object. The live function checks exact masks. The archived replay checks equal areas as a proxy. The saved overlaps also agreed for both accepted retries on 016, which does not establish pixel identity. This restriction does not apply to the two-short-part review.

## Changed logical outlines

| Seed | Bag | Previous Dice | New Dice | Reason |
|---|---|---:|---:|---|
| 42 | 016 | 40.05% | 81.72% | Retry direction |
| 42 | 102 | 60.05% | 70.42% | Both short |
| 42 | 108 | 42.74% | 82.00% | Both short |
| 7 | 016 | 39.58% | 82.81% | Retry direction |
| 7 | 102 | 61.62% | 73.93% | Both short |
| 7 | 104 | 72.30% | 88.53% | Both short |

Mean logical Dice per bag rose from 82.21% / 83.02% to 82.88% / 83.54%. No healthy or physical predictions changed in the selected replay. Both runs now have zero logical photos below 50% Dice across all five collections. Of 561 logical photos, 455 / 461 exceeded 80%. The lowest scores were 52.54% / 51.16% on connector 057.

## Verification

The shared mobile selection previously qualified only screw bags. The first command refits both endpoint models and compares proposals on all 341 bag photos. The second merges archived counts with the [preceding stage](SITE_PANEL.md) and checks annotation sizes. The first experiment remains archived as a control. Earlier stages are not refitted by these commands. This is retrospective development and requires blind validation.

```sh
python -m normal_parts.site_retry_axis_check "$BAG"
python -m normal_parts.site_retry_axis_results "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
```
