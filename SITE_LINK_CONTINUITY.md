# Learning to locate interrupted links

After [predicting the opposite attachment](SITE_PAIR_OFFSETS.md), 12 logical connector images still had no overlap. In eight of them the learned linking color vanished for at least one full column of the low-resolution image. In four, the two ends met or overlapped in the image. A search for empty columns alone could never find all twelve.

## Training on intact examples

The [continuity model](normal_parts/site_link_continuity.py) reuses the discovered supports and the learned linking colors at the original image resolution. It removes small disconnected color matches and measures the amount of linking material in each column and the change in its center across three columns.

We generated 2,000 training examples per seed from healthy strips. We left some intact and created three types of edits in others.

* Cut out a section and displace the far end.
* Overlap two displaced sections.
* Shift one side abruptly without changing its thickness.

The edit supplies the training label. Three one-dimensional convolution layers predict which columns were edited. We require at least three consecutive scores above the largest healthy training or validation score. For gaps we interpolate between the visible ends using the median healthy thickness. For overlaps we include both transverse positions.

An earlier prototype trained on cuts and overlaps recovered 11 of the 12 logical misses. The remaining example kept almost the same thickness but abruptly changed position. Adding jumps and measuring displacement across three columns recovered that example at both seeds. These changes were developed using benchmark feedback.

## Matched evaluation

We fitted the new stage on the connector collection, repeated the prior connector pipeline with its existing fitted tint model, and verified that it reproduced the prior pixel counts on all 312 images. Applying continuity before the color reviews had displaced an existing prediction on one damaged photo. The final implementation runs the new proposals last and only fills empty predictions. We checked every prior nonempty result for equality.

At each seed, 33 previously missed defects gained overlap. These comprised 12 logical cases and 21 structural cases. Mean Dice on the 12 interrupted wires was 82.29% and 80.93%. Some structural masks covered only a small portion of the damage. Any overlap counts as a hit in the following table.

| Connectors | Before, seeds 42 / 7 | After, seeds 42 / 7 |
|---|---:|---:|
| Logical photos with overlap out of 108 | 96 / 96 | 108 / 108 |
| Structural photos with overlap out of 85 | 45 / 44 | 66 / 65 |
| Healthy alarms out of 119 | 0 / 0 | 0 / 0 |
| Pooled logical Dice (%) | 89.595 / 89.601 | 89.650 / 89.656 |
| Pooled structural Dice (%) | 86.574 / 86.430 | 86.845 / 86.640 |
| Pooled combined Dice (%) | 89.435 / 89.433 | 89.500 / 89.494 |
| Mean logical Dice per defective photo (%) | 63.076 / 63.113 | 72.219 / 72.105 |
| Mean structural Dice per defective photo (%) | 45.375 / 44.397 | 56.523 / 55.987 |
| Mean combined Dice per defective photo (%) | 55.280 / 54.870 | 65.307 / 65.007 |

## Five-product replay

Only connectors took the paired route. We reused the preceding counts for the other four products and verified the reference pixel counts across all 1,568 photographs. All 15 pooled targets still pass at both seeds.

| Measure | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice (%) | 89.226 | 89.160 |
| Pooled structural Dice (%) | 86.880 | 86.090 |
| Pooled combined Dice (%) | 88.995 | 88.853 |
| Mean combined Dice per defective photo (%) | 71.681 | 71.500 |
| Logical misses out of 561 | 18 | 19 |
| Structural misses out of 432 | 91 | 92 |
| Healthy alarms out of 575 | 0 | 0 |

This remains a retrospective experiment. The model learns from healthy photos, but the routing, profile measurements, edit types, sampling widths and mask construction remain engineered. The method assumes a visible link of fairly consistent thickness between two detectable supports. A new product or a different resolution may violate these assumptions.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --link-continuity "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

Use `--paired-offsets` for the preceding configuration.
