# What moves inside a region while its total amount stays constant?

The [unordered set search](SITE_SET_COMPLETION.md) discovered 15 repeated dark regions on pushpins. These were mostly background. Comparing the dark regions gave just 3.38% pooled logical Dice. We tested whether normal examples alone could reveal what they contain.

## Learning the contents

For each product we mark pixels inside the selected regions in more than half the training photos. We keep the layout only if the resulting connected regions above the earlier area minimum match the discovered count. Bottles and breakfast boxes each supplied two regions and pushpins supplied 15. Bags and connectors did not qualify.

The [network](normal_parts/site_cell_conservation.py) learns a foreground weight for each of 512 quantized colors. Its objective rewards changes in weight at the same pixel between successive sampled photos and penalizes variation in the sum of weights inside each region. For example, a yellow head can move from left to right while occupying about the same area. A constant background earns no movement reward. The system receives no pin color, location or shape.

We fit a small network with 12 candidate outputs on every sixth healthy training image. The lowest training loss selects one output. A control selects the best single color channel and threshold under the same loss. We estimate the typical foreground amount per region from all healthy training photos. The decision rule assumes that less than half the median implies a missing item and more than 1.5 times the median implies excess material. Missing items mark the region, excess items mark foreground pixels. Both seeded networks must pass all healthy validation photos before the branch is used. This rule does not establish that the learned quantity is an actual object count.

## Logical localization

Pairs report seeds 42 and 7. Healthy alarms contribute to pooled Dice.

| Product | Previous pooled Dice (%) | Single threshold (%) | Neural pooled Dice (%) | Neural mean Dice (%) | Any overlap | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottle | 15.027 / 15.128 | 0.000 | 22.595 / 19.837 | 17.753 / 15.298 | 57 / 58 of 142 | 1 / 3 of 94 |
| Breakfast box | 30.796 / 31.782 | 52.372 | 52.175 / 52.180 | 30.566 / 30.680 | 36 / 36 of 83 | 0 / 0 of 102 |
| Pushpins | 3.379 / 3.379 | 91.044 | 91.545 / 91.168 | 73.439 / 72.080 | 78 / 78 of 91 | 0 / 0 of 138 |

The threshold control also overlapped 78 pushpin cases. Most of the gain comes from measuring contents inside a stable region. The network improved bottle results over a single channel, but both bottle runs still missed most defects. Breakfast-box overlap fell from 40 and 41 cases despite higher pooled Dice. The 13 missed pushpin cases need a separate check for changes to boundaries.

## All five products

| Standalone pipeline | Pooled logical Dice (%) | Mean per defective photo (%) | Overlap / 561 | Healthy alarms / 575 |
|---|---:|---:|---:|---:|
| Previous reflected views | 39.609 / 39.497 | 21.631 / 22.073 | 234 / 233 | 36 / 39 |
| Single-channel control | 56.368 / 55.975 | 32.974 / 33.260 | 247 / 245 | 15 / 19 |
| Learned conserved amount | 58.058 / 57.406 | 37.655 / 37.116 | 303 / 302 | 16 / 22 |

We reloaded all five collections from disk for the new branch using the previously discovered groups. All three accepted collections matched the in-memory neural pixel counts on every photo. Both remaining collections declined as expected. The aggregate reuses their cached fallback scores.

The fallback retains the [reflected endpoint experiment](SITE_PROFILE_VIEWS.md) on bags and the earlier region method on connectors. The latter still missed every logical connector defect. This standalone experiment remains well below the five-product target. The stronger hybrid detector and all structural results are unchanged.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --conservation "${roots[@]}"
python -m unittest discover -s tests -p test_site_cell_conservation.py
```

The conservation columns show the single threshold and neural seeds 42 and 7. The aggregate uses the neural columns where the layout and validation checks pass.
