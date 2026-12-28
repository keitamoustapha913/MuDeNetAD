# Finding a break when the part count is correct

A broken rim can still look enough like a normal part to be counted. The [original gap network](SITE_ARC_GAP.md) reviewed large inventory warnings. It missed damage when the count looked normal or when a different part had a small warning.

## What changed

We sample the brightness from the center outward in 128 directions around each compact candidate. Within the ring learned from healthy training photos, measure the average absolute change between adjacent radii. Average over nine neighboring directions, wrapping around the circle. An unusually flat stretch can indicate a gap.

The lowest validation value was 2.241 in both runs. Consider only candidates with a positive detector score. If the smoothest sector falls below the validation minimum, combine the affected directions with those predicted by the existing neural gap model. The network learned from sections erased from healthy parts. Project the directions onto the learned ring with a two-pixel margin.

This check runs after the other mobile inventory checks. An overlapping previous warning is retained. A disjoint warning is replaced. This assumes one defect explains the image and could hide a second real fault.

## Paired replay

Each pair shows seeds 42 and 7. We compared different ways of drawing a mask after the same low-variation check.

| Method | Structural Dice | Mean per damaged bag | Complete misses |
|---|---:|---:|---:|
| [Before review](SITE_SPAN_AGREEMENT.md) | 67.810 / 66.656% | 57.891 / 56.126% | 15 / 15 |
| Low variation alone | 68.356 / 67.311% | 59.045 / 58.018% | 12 / 12 |
| Neural directions alone | 68.461 / 67.313% | 60.002 / 58.573% | 12 / 12 |
| Both | 68.461 / 67.404% | 60.002 / 58.915% | 12 / 12 |
| Both with margin | 68.516 / 67.492% | 60.313 / 59.249% | 12 / 12 |

Only three masks changed per run. Both recovered 023 and 029. The third was 039 at seed 42 and 032 at seed 7. Logical and healthy predictions were unchanged. We compared margins from zero to three pixels using test performance, so this is a retrospective result.

Use the [inventory command](SITE_INVENTORY_TOTALS.md#reproduction) on screw bags omitting `--dim-span`, with and without `--arc-texture`. The angular window, score cutoff, margin and choice of when to replace an earlier warning remain engineered.

## Verification and remaining errors

We refitted the gap network and recalibrated the texture threshold at each seed using the fitted compact detector. Applying the new stage to the same incoming masks reproduced every output mask across 341 photos per seed. The preceding pair review was independently verified end to end. We did not refit the entire five-product pipeline for this replay. All 1,180 site tests passed.

The largest remaining complete miss in both runs is 067, a low-contrast elongated object covering 4,957 pixels. On 062, the detector highlights small portions of an unusual smooth shaft and misses most of its 5,876 pixels. Both suggest checking whether the detector learns the expected surface texture along a whole component.
