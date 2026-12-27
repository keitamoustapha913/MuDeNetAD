# Measuring cuts when the end of a connection is faint

After the [surface checks](SITE_FLECK.md), four of 108 logical connector photos still had zero overlap in both runs. The earlier [path network](RELINK.md) recovered three of them. It found a sideways step on 007 and incompatible attachments on 014 and 086. On 000 it failed to see an endpoint. It tried a lower contrast threshold for attachment compatibility, then stopped before testing the recovered wire for a cut.

## Recovering the missing measurement

Estimate contrast from the visible span, leaving the support detector unchanged. When the original path was incomplete, require the recovered path to reach both ends before applying the learned step detector. Calibrate again on recovered paths from normal training and validation images. In these runs the maximum healthy scores stayed at 8.02 and 8.65. The new scores on 000 were 20.32 and 12.97.

This located the step but only marked five columns. The ends overlap, so the wire becomes wider just before the center shifts. A second network learns from simulated overlaps, gaps, steps and clutter on normal width and center traces. It extends an existing cut into contiguous columns with evidence of overlap. It cannot initiate a warning or replace columns already outlined. The training window spans roughly four learned wire widths.

| Logical photo 000, 217 annotated pixels | Seed 42 hit / predicted | Seed 7 hit / predicted |
|---|---:|---:|
| Fixed width at the step | 31 / 51 | 31 / 51 |
| Learned step boundaries | 44 / 69 | 41 / 68 |
| With overlap extension | 158 / 183 | 155 / 182 |

The extension increased Dice on this photo from 30.77% to 79.00% and from 28.77% to 77.69%. The other three recoveries came from the earlier path model. Photo 014 still has 9,328 extra highlighted pixels. The profile model also changed some proposals on photos with existing predictions, which take priority and remain unchanged.

## Connector results

| Measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Logical misses, before → earlier path model → recovered path | 4 → 1 → 0 | 4 → 1 → 0 |
| Mean logical Dice per photo, before → final | 80.07% → 82.99% | 80.66% → 83.53% |
| Pooled logical Dice, before → final | 93.60% → 93.81% | 93.60% → 93.81% |
| Healthy alarms, unchanged | 4 | 3 |

All changes are restricted to earlier empty predictions. The same normal support discovery ran on all five products. Only connectors qualified. These improvements were guided by inspecting benchmark failures and the overlap extension improved just one final prediction per run. Blind generalization remains untested.

## Reproduce

The first command refits the paired support model, step detector and overlap extension where applicable. The second compares archived controls and checks masks' annotated areas across the five products. It uses saved counts for earlier stages.

```sh
python -m normal_parts.site_retry_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
python -m normal_parts.site_retry_results "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
```
