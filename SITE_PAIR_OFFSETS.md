# Predicting where a link should end

The [previous detector](SITE_TEMPLATE_SCALE.md) sampled the middle portion of a link between two recurring regions. A curved link could look nearly level in that crop even when it entered different positions on the two sides. Ten such connector photos received empty predictions.

## Learning from healthy pairs

The [new predictor](normal_parts/site_pair_offsets.py) uses the same discovered pair and color palette. It measures the median position of the linking material in a six-column strip next to each inner edge. It repeats that measurement 12 grid pixels farther along the link. All measurements use the existing 256 × 192 grid, after orienting the pair along the horizontal axis.

A shared neural network sees the local offset, support height, support slope, change along the link and slope between the supports. Given either end, it predicts the opposite offset. The opposite measurement supplies the training target automatically. Both directions contribute to the loss. No connector names, slot numbers or annotated coordinates enter training.

We average the two absolute prediction errors and compare the result with the largest healthy training or validation error plus one grid pixel for endpoint rounding. A prototype without this allowance flagged a healthy photo. A direct comparison of nearby offsets also confused damaged supports with position errors. We now decline proposals for missing measurements, unusually steep supports, excessive local drift or attachments outside the support height.

The predictor can fill an empty neural prediction. Existing warnings and surface corrections take precedence. The mask spans both candidate positions between the supports, with a margin of twice the typical link thickness on each side. This encodes uncertainty about which side should move. The network learns the relationship. The sampling, filtering and mask geometry remain engineered.

## Matched evaluation

We fitted both configurations from the connector source images and applied the same downstream color checks using the existing fitted tint model. The baseline reproduced every prior connector pixel count. Of 312 photos, only ten changed at either seed. Each previously missed position error now had overlap, with mean Dice of 86.65% across those ten. The remaining 12 logical misses were interruptions in the wire.

| Connector measure | Before, seeds 42 / 7 | After, seeds 42 / 7 |
|---|---:|---:|
| Pooled logical Dice (%) | 87.389 / 87.395 | 89.595 / 89.601 |
| Mean logical Dice per defective photo (%) | 55.052 / 55.090 | 63.076 / 63.113 |
| Logical photos with overlap out of 108 | 86 / 86 | 96 / 96 |
| Pooled structural Dice (%) | 86.574 / 86.430 | 86.574 / 86.430 |
| Pooled combined Dice (%) | 87.345 / 87.343 | 89.435 / 89.433 |
| Mean combined Dice per defective photo (%) | 50.790 / 50.381 | 55.280 / 54.870 |
| Healthy alarms out of 119 | 0 / 0 | 0 / 0 |

## Five products

Only connectors used the paired route. We reused the preceding counts for the other four products and checked the reference pixel counts across all 1,568 photos. All 15 pooled targets still pass at both seeds in this replay.

| Measure | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice (%) | 89.215 | 89.148 |
| Pooled structural Dice (%) | 86.851 | 86.067 |
| Pooled combined Dice (%) | 88.982 | 88.841 |
| Mean combined Dice per defective photo (%) | 69.733 | 69.530 |
| Logical misses out of 561 | 30 | 31 |
| Structural misses out of 432 | 112 | 113 |
| Healthy alarms out of 575 | 0 | 0 |

Benchmark errors and overlays informed development, including the reliability checks. These are retrospective results. The test images are shared across seeds. The results leave small breaks and many physical defects unresolved and do not demonstrate blind transfer to a new product.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --paired-offsets "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

Use `--template-scale` for the preceding configuration.
