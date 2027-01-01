# Finding a shortage after the compact parts are accounted for

The [learned mix and shortage experiment](MOVING_BALANCE.md) missed 99 logical bags. Fourteen of those accounted for about 87% of the missed annotated pixels. In many of those photos only one long component remained visible. A healthy photo can also have only one connected region when two objects touch. The smallest second region on normal validation images had zero area. Area alone could never fall below that limit.

## Learning from normal bags

We reused the [moving patch search and remaining regions](MOTIF_SPACE.md). Only screw bags qualified in the earlier five-product search. Across 360 healthy training photos, the largest stable drop in median region size occurred after two regions. The training code marks the interior along each selected region's long axis. These approximate labels sometimes include merged components and reflections.

A network sees 11 by 11 grayscale patches on a grid with a 192-pixel long edge. It learns to distinguish marked interiors from other bright locations. We sum its probabilities at pixels brighter than the training 90th percentile. We divide this sum by the healthy validation median and add the second region's area divided by its training median. A shortage requires a total below every healthy validation total. A control assigns equal weight to all bright locations. Another comparison rescales brightness between the median and 99th percentile inside the estimated enclosure and zeros the outside.

## Separating the effects

We retain the previous compact inventory warnings. The original outline comes from training positions. The free-space outline uses the estimated enclosure minus visible bright material. The last four rows use the same free-space outline. Both training seeds reproduced these figures.

| Added check and outline | Logical overlap out of 137 | Logical Dice | Mean logical Dice | Combined Dice |
|---|---:|---:|---:|---:|
| Area only, original | 38 | 61.04% | 20.10% | 58.54% |
| Network and area, original | 44 | 67.78% | 23.62% | 65.15% |
| Area only, free space | 38 | 72.42% | 23.41% | 69.24% |
| Bright pixel count and area, free space | 39 | 73.75% | 24.11% | 70.55% |
| Adjusted brightness network and area, free space | 41 | 76.46% | 25.51% | 73.21% |
| Original brightness network and area, free space | 44 | 80.12% | 27.63% | 76.82% |

The six new warnings using original brightness all overlap logical annotations. The combination still gives broad warnings on three damaged bags and none on 122 healthy bags. Using the full enclosure instead of free space yields 79.81% logical Dice. The narrow margin over 80% depends on that outline choice. The original brightness network alone with free space gave 71.66% and 70.92% logical Dice at seeds 42 and 7. Both sources of evidence matter.

This retrospective comparison replays saved compact warnings and changes their outlines. The method retains engineered region proposals, brightness selection and enclosure estimation. It has no independent damage detector. It misses 93 logical bags and remains below the [existing hybrid inspector](FIVE_PRODUCT_PROGRESS.md). It does not establish transfer to other products.

## Reproduce

Use the environment in [the setup guide](LIVE_INVENTORY.md) with the committed compact inventory records. The audit prints seed, check, outline, counts of logical and physical photos with overlap, healthy alerts, pooled and mean logical Dice and pooled combined Dice.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m moving_remainder_check .artifacts/cross/screw_bag | cmp - moving_remainder_results.txt
python -B -m moving_remainder_audit
python -B -m unittest tests.test_moving_remainder tests.test_moving_balance tests.test_moving_evidence
```
