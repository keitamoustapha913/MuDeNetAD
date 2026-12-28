# Can one damaged patch stand out on a moving component?

The [second spot check](SITE_INTERIOR.md) needs two separated minima. Healthy stems can be darker than single cuts, so a simple ranking by darkness picked healthy examples ahead of the remaining damage. We tested whether a network could learn the outline of one irregular dark mark from artificial edits on normal component crops.

## Learning the outline

The optional `--curved` comparison follows `--interior`. It reuses the learned surface and estimated centers. Only breakfast boxes supplied an eligible surface across the five collections in both runs. The procedure takes no product name or component coordinates. It preserves any nonempty incoming mask.

Each start supplied 1,051 crops from 351 healthy training boxes. We reduce each crop to 48 by 48, draw a rotated, curved ellipse with a smoothly perturbed centerline, and darken it by a random amount. We leave about 30% of examples unchanged. The edit opacity gives a pixel target without real defect labels.

The convolutional network takes color and local contrast channels. It reduces spatial resolution once, uses dilated filters for context, then predicts four values per cell and rearranges them into a full resolution crop. We train for 400 batches of 16 with binary cross entropy. Changing the seed varies discovery, edits, initialization and sampling.

We compare the predicted probabilities with a control measuring brightness loss relative to a local average. Both maps are averaged over 13 by 13 cells. We exclude the outer six cells from the peak search. Each limit is the largest healthy peak across training and validation. We trace the connected area above half the peak and project it onto the original component. A second neural output uses the same alarm decision and traces the unsmoothed map. The simulation, scale, smoothing and outline rules are engineered. We compared several widths after inspecting development results.

## Replay over five collections

We refit the new stage on the preceding learned regions and evaluated every eligible empty mask, carrying earlier counts forward elsewhere. The brightness control changed nothing. Both neural outputs changed only breakfast box 069, with 1,191 marked pixels. It was missed in both previous runs.

| Outline | Seed 42 correct / predicted | Dice | Seed 7 correct / predicted | Dice |
|---|---:|---:|---:|---:|
| Raw | 825 / 830 | 81.64% | 660 / 661 | 71.27% |
| Smoothed | 946 / 970 | 87.55% | 895 / 961 | 83.18% |

| With smoothing | Seed 42 | Seed 7 |
|---|---:|---:|
| Box structural misses | 15 → 14 | 19 → 18 |
| Mean structural Dice per damaged box | 58.41% → 59.38% | 56.57% → 57.50% |
| Pooled box structural Dice | 87.39% | 87.13% |
| Structural misses across five products | 29 → 28 | 31 → 30 |
| Mean structural Dice across 432 damaged photos | 72.31% → 72.51% | 71.98% → 72.17% |

All 15 pooled goals still pass. No healthy or logical predictions changed. This is a retrospective result on a single additional photo. A fresh end-to-end rerun and blind evaluation remain open.

## Where the network fails

We applied three challenges independently of the earlier pipeline, starting from empty masks on 102 healthy test boxes. The detector re-estimated centers after each edit. The single and paired disks follow the earlier spot challenge. For bends we used seed 73 to draw two joined line segments at native resolution on one detected component, varying angle, width, length, bend and darkness. Hits require any overlap. Mean Dice includes zeros.

| Bent mark comparison | Hits, starts 42 / 7 | Mean Dice, starts 42 / 7 |
|---|---:|---:|
| Local brightness | 3 / 3 | 1.97% / 1.97% |
| Raw neural outline | 18 / 39 | 16.63% / 35.33% |
| Smoothed neural outline | 18 / 39 | 12.55% / 24.69% |

All three methods missed all single and paired disk edits in both starts. Smoothing improved the real example but reduced average overlap on bent strokes. Sensitivity varied substantially between starts. The stage is a narrow supplement and the earlier spot check remains useful.

## Reproduction

```bash
python -m normal_parts.site_interior_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --curved
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --curved
python -m unittest tests.test_site_curved tests.test_site_interior tests.test_site_scar tests.test_site_exposure
```

Expected SHA-256 digests of the sorted JSON count dictionaries for `curved_neural`, following the [exposure verification](SITE_EXPOSURE.md#fresh-five-product-verification) convention.

| Seed | Replay digest |
|---|---|
| 42 | `b066e3390b5d9bc3aab3e58d7640c54193676ada0785fe698920ca13e297e9b0` |
| 7 | `1bef8bb85dd0bf360962d8f1b276467b7b3e430d281066cc389a14e17defd2a8` |
