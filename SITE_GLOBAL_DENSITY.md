# Does one texture model work across all five products?

The [item density experiment](SITE_ITEM_DENSITY.md) recovered two damaged breakfast boxes using an upstream model that identified recurring items. That experiment could only operate on boxes. Here we remove the dependence on candidate items and apply the same learning procedure to the entire image for each of the five collections.

## What the comparison measures

The [standalone detector](normal_parts/site_global_density.py) takes every twelfth healthy training photo in filename order. It estimates the joint density of the same 18 color and texture measurements on a four-pixel grid. It fits a fresh normalizing flow per collection and seed. All settings are shared. The network receives no product names, component coordinates, prior warnings or real defect examples.

The global check uses negative log likelihood, averaged over three by three grid points. It flags locations above the highest response on any healthy validation photo. A rare but healthy feature near a label can set that threshold for an entire product.

The spatial check asks how surprising the same response is near this position. It estimates the first two moments of the smoothed scores in a nine by nine neighborhood over healthy validation images. It subtracts the local mean and divides by the local standard deviation plus the larger of 0.05 and the median standard deviation. During calibration each photo is excluded from its own reference. The largest of these held-out scores sets the threshold. During testing every validation photo contributes to the reference.

Each method projects all above-threshold cells to the 640-pixel long-edge image using nearest-neighbor interpolation. Healthy false positives count against pooled structural Dice. Every damaged photo counts equally in mean Dice, including zero-overlap misses. Logical anomalies are excluded from this structural experiment. This tests the same algorithm with healthy examples of each product. It does not show transfer of a single fitted network to a new collection.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_global_density "${roots[@]}" --seeds 42 7
python -m unittest discover -s tests -p test_site_global_density.py
```

## Standalone results

Pairs show seeds 42 and 7, with the same 575 healthy and 432 physically damaged photos in each run. The first run used the CLI. The second used the same functions on cached images, reusing scores over previously blank photos and separately scoring the rest. We checked the second run's annotation areas against the upstream audit.

| Product | Global mean Dice (%) | Spatial mean Dice (%) | Global misses | Spatial misses |
|---|---:|---:|---:|---:|
| Juice bottles | 18.681 / 9.963 | 13.178 / 7.857 | 54 / 74 | 67 / 77 |
| Breakfast boxes | 3.830 / 6.262 | 5.877 / 6.460 | 80 / 78 | 76 / 78 |
| Screw bags | 7.927 / 12.298 | 7.828 / 9.546 | 69 / 61 | 70 / 66 |
| Splicing connectors | 11.879 / 13.817 | 7.533 / 13.948 | 60 / 53 | 66 / 52 |
| Pushpins | 12.471 / 11.846 | 12.720 / 12.411 | 56 / 50 | 56 / 49 |
| **All** | **11.043 / 10.747** | **9.445 / 9.939** | **319 / 316** | **335 / 322** |

Spatial normalization reduced healthy alarms from 13 to 3 in the first run and from 13 to 12 in the second. Pooled structural Dice fell from 6.124 / 7.600% to 5.012 / 6.397%. Frequently changing areas can contain both harmless variation and real damage. Standardization can suppress both. Neither standalone detector approaches the structural target.

Two previously missed connector photos, 003 and 040, showed a large global response in both runs. That observation motivated testing whether unusually strong evidence can supplement the existing detector. Any such follow-up is retrospective.
