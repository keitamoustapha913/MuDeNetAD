# Can one inventory include both compact parts and elongated objects?

The [single-family experiment](SITE_SET_COMPLETION.md) could identify two kinds of compact parts in screw bags. It had no way to tell whether both expected screw lengths were present. This experiment adds a search for recurring lengths to the same five-product evaluation. It only measures logical localization.

## What the algorithm learns

On every third healthy training photo, the [contour search](normal_parts/extent_sets.py) looks for lengths that recur across many images in different orientations. It found peaks at 113 and 171 pixels on bags, one at 100 on bottles and none on the other three products. Only bags qualified for the joint test, which requires at least two peaks and a validated compact inventory. No product name selects this branch.

The [new code](normal_parts/site_family_completion.py) aligns contours within 9% of a learned length, normalizes brightness and contrast, and learns a median appearance. It checks both orientations. For each length, the minimum acceptable similarity is the lower of the first training percentile and the worst healthy validation score. A nonpositive threshold disqualifies the family.

We represent each compact object by its predicted type. Each length gets one slot indicating whether any sufficiently similar object exists. We combine the slots and ask the same networks trained on the other four products to predict each hidden entry. The target product supplies healthy reference data. Presence alone cannot distinguish one screw from two of the same length. Multiple contours can also describe the same physical part.

## Screw bags

All rows retain the existing compact count alarms. A composition conflict normally highlights the area where compact parts appeared during training. Both training seeds gave the same results here.

| Check | Pooled logical Dice | Mean per defective photo | Any overlap / 137 | Healthy alarms / 122 |
|---|---:|---:|---:|---:|
| Compact types | 67.839% | 26.788% | 50 | 2 |
| Length presence | 32.696% | 17.170% | 58 | 7 |
| Joint learned prediction | 57.261% | 30.677% | 80 | 7 |
| Direct type counts and length presence | 57.261% | 30.677% | 80 | 7 |
| Joint prediction with duplicate outlines | 59.873% | 29.487% | 76 | 7 |

The joint alarms added 30 overlapping defective photos and five healthy alarms. Each new warning covered 126,701 pixels. Some true defects covered fewer than 1,000. Pooled Dice fell even though the mean per defective photo improved. The direct rule matched the neural predictions on the reported metrics.

For the outline control, we changed only new warnings where the two strongest spatially distinct qualifying candidates shared a length class. Marking both rotated rectangles narrowed 16 warnings but lost all overlap in four photos. A useful next test is to distinguish a genuinely missing part from an incorrect length by independently detecting endpoints before assigning a length class.

## All five products

| Standalone experiment | Pooled logical Dice | Mean per defective photo | Any overlap / 561 | Healthy alarms / 575 |
|---|---:|---:|---:|---:|
| Previous, seeds 42 / 7 | 33.254 / 33.552% | 11.446 / 11.603% | 152 / 153 | 28 / 27 |
| Joint, seeds 42 / 7 | 32.771 / 33.037% | 12.396 / 12.552% | 182 / 183 | 33 / 32 |

The engineered contour search and slot encoding remain assumptions. This retrospective diagnostic does not establish generalization or improve pooled localization. The stronger hybrid results are unchanged.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --families "${roots[@]}"
python -m unittest discover -s tests -p 'test_site_*completion*.py'
```

For qualifying collections the template columns are compact 42 and 7, length presence, joint 42 and 7, and direct. The separate outline control prints its two seed results. The routed aggregate uses the joint columns where available.
