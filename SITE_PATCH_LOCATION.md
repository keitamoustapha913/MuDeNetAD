# Can patch appearance reveal a division inside a compartment?

The [conserved foreground search](SITE_CELL_CONSERVATION.md) found two stable regions in breakfast boxes. The larger one includes two materials that can be absent independently. Checking their total amount gave 52.18% pooled logical Dice and overlap on 36 of 83 logical photos.

## Learning the split

We train a [small network](normal_parts/site_patch_location.py) on every sixth healthy training image. It receives color and texture statistics at two scales and predicts the patch's horizontal and vertical coordinates. Locations supply the training targets. The network only sees appearance at inference.

For each stable region, we average the predicted coordinates at each site over training photos. We project the averages onto their leading principal axis and separate them into two groups. Each group must cover at least 20% of the region. We retain the split if its two centers reduce squared error on healthy validation predictions by more than half compared with a single center. Both seeds must find a split for the branch to run.

The two-center model reduced error by 63.13% and 60.45% inside the larger breakfast-box region. The other region gave only 22.11% and 21.07%. This produced three regions without supplying material labels, the boundary or the final number of regions. The criterion is a designed threshold, and the algorithm can divide a region only once.

## Detecting a changed mixture

We reuse the [material statistics](SITE_MATERIAL_CODES.md) with the location network's first hidden layer. We compare regional means and standard deviations with the healthy training distribution and set a limit using the largest validation distance. The unsplit control uses the same network and scoring.

A second check looks for missing appearances. For each region we project standardized patch features along 128 seeded random directions. For each direction we measure the lower 3% quantile. If a previously common patch type disappears, a lower quantile can rise. We flag a region when its largest standardized rise exceeds every healthy training and validation example. Both checks mark the entire affected region. They cannot establish which individual object is missing.

## Breakfast-box logical localization

Pairs report seeds 42 and 7. Mean Dice includes zeros on missed logical photos. All four methods raised zero alarms on the 102 healthy test photos.

| Method | Pooled Dice (%) | Mean per defective photo (%) | Overlap / 83 |
|---|---:|---:|---:|
| Previous conserved foreground | 52.175 / 52.180 | 30.566 / 30.680 | 36 / 36 |
| Location features, original regions | 58.629 / 58.083 | 37.926 / 37.060 | 50 / 49 |
| Split by predicted location | 71.175 / 72.265 | 60.119 / 62.011 | 66 / 67 |
| Also check missing appearances | 72.863 / 73.536 | 66.576 / 66.917 | 72 / 72 |

A separate attempt to mark only unusual patches when their fraction exceeded the healthy range lowered mean Dice to 57.24% and 58.47%. We retained whole regions for this experiment. Some remaining errors involve fruit inventories or small misplaced pieces. Accurate instance counts and smaller outlines are still needed.

## Five-product standalone comparison

| Method | Pooled logical Dice (%) | Mean per defective photo (%) | Overlap / 561 | Healthy alarms / 575 |
|---|---:|---:|---:|---:|
| Previous paired attention | 71.996 / 71.512 | 48.253 / 47.721 | 389 / 388 | 11 / 17 |
| Include location splits | 75.732 / 75.460 | 53.581 / 53.082 | 425 / 424 | 11 / 17 |

We reloaded all five collections for the new branch using the previously discovered groups. Only breakfast boxes qualified. The 185 breakfast-box pixel-count rows matched the prototype for both seeds. The aggregate reuses the four unchanged fallback results and preserves all 1,136 reference areas. This retrospective logical experiment leaves the stronger hybrid pipeline unchanged. It does not evaluate structural damage.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --patch-location "${roots[@]}"
python -m unittest discover -s tests -p test_site_patch_location.py
```

The six location columns show the unsplit, split and combined checks at seed 42, then at seed 7. The routed aggregate uses the combined check where eligible and the preceding [paired attention pipeline](SITE_PAIR_ATTENTION.md) elsewhere.
