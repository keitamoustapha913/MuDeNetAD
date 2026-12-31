# Five-product progress and the breakfast box boundary check

The detector learns from healthy photographs. It checks which parts belong together on bottles, where materials belong in boxes, how many objects belong in bags, which tray positions should hold pins and how wires meet connector ends. The selection and combination rules still include human design.

Dice measures overlap between the predicted area and the annotated defect. A perfect outline scores 100%. Pooled Dice counts pixels across photographs, giving large defects more influence. Mean Dice gives each defective photo the same weight.

| Product at seed 42 | Pooled logical | Pooled structural | Pooled combined | Mean structural | Structural photos with overlap |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 88.50% | 86.90% | 88.30% | 77.96% | 91/94 |
| Breakfast box | 91.26% | 89.38% | 90.79% | 65.64% | 81/90 |
| Screw bag | 92.85% | 85.19% | 92.70% | 75.80% | 78/82 |
| Pushpins | 94.16% | 85.16% | 94.02% | 80.65% | 81/81 |
| Splicing connectors | 95.57% | 89.38% | 95.24% | 73.41% | 81/85 |
| All five | 92.56% | 88.57% | 92.17% | 74.59% | 412/432 |

Seed 7 reached 92.48%, 88.59% and 92.10% pooled, respectively. Both runs cleared all 15 pooled thresholds. All 561 logical cases had some overlap and all 575 healthy images stayed clear. Structural misses totaled 20 and 21. Even one correctly marked pixel qualifies as overlap.

These are incremental results using saved counts for earlier stages on a benchmark that informed development. They do not establish blind performance or confirm a complete fresh run of the latest pipeline.

## When another ingredient fills the space

The [previous boundary check](MIXTURE_FOOTPRINT.md) could tell when the expected material was still visible. A weak response left two possibilities. The region could be empty, or another material could fill it. Trying the neighboring classifier directly reduced Dice on logical photo 072 from 80.46% to about 68.4% at seed 42. That classifier had learned to reject examples from the neighboring region.

We now train an additional classifier on the combined interiors of each connected group of adjacent materials. It learns to distinguish those materials from the surrounding area. Each region gets its own minimum coverage from healthy validation images using the same rule as the earlier check. When the expected material has low coverage but the group has enough coverage, we keep the visible group pixels inside the expected region. Otherwise the earlier decision stands. This can trim an existing whole-region warning. It cannot raise an alarm on a previously missed image.

Six logical and seven structural breakfast photos improved at both seeds. Mean Dice on these 13 rose from 89.01% to 89.88% and 89.93%. Breakfast pooled logical Dice increased from 91.16% to 91.26% and from 91.28% to 91.38%. Structural Dice rose from 89.26% to 89.38% and from 89.29% to 89.43%. In an isolated test with rotated training and evaluation photos, all 13 improved again. Mean Dice rose from 88.92% to 89.67% and 89.60%.

## Reproduction

Use the environment and ordered roots in [the five-product setup](LIVE_INVENTORY.md). The first two commands evaluate hypothetical whole-region warnings. The loop runs the complete image pipeline. Add `--without-shared-coverage` for the preceding version.

```bash
python -m normal_parts.mixture_footprint_check "${roots[@]}"
python -m normal_parts.mixture_footprint_check --rotate "${roots[1]}"
for seed in 42 7
do
    python -m normal_parts.live_composition_check "$seed" "${roots[@]}"
done
```

The [incremental archive](normal_parts_mixture_occupancy_results.json) stores annotated, overlapping and predicted pixel counts before and after each change. Equal counts cannot establish identical outlines.
