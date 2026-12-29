# Did the camera see another part, or the same part twice?

The [previous standalone experiment](SITE_CELL_CENTERLINE.md) left screw bags below the structural target. Three large warnings on healthy bags in the second run came from finding the same long object twice. Sometimes the detector started at opposite ends. Dismissing every repeated view would be risky because a separate extra object can still be present elsewhere in the bag.

## How the check works

The optional [inventory review](normal_parts/site_profile_inventory.py) runs on existing warnings when the profile model has learned two distinct lengths and the compact object count looks normal. It compares both ends of each proposed object in both directions. Two distinct objects can touch at one end.

The [network trained with synthetic additions](normal_parts/site_blended_parts.py) looks for material outside the two main objects. If it finds little evidence, the review can clear a strong third detection that retraces one of the first two. This requires the first two to represent different expected lengths.

When the network finds a separate elongated region, the review estimates its length in image pixels and compares it with the median lengths measured on normal training photos. It outlines both examples of the type that occurs twice. An uncertain length or shape leaves the previous decision in place. Earlier, more specific damage checks retain priority.

The lengths, normal outlines and validation scores come from healthy photos. The two-length inventory assumption, matching tolerances and outline expansion are engineered. This experiment uses benchmark feedback and does not establish blind generalization.

## Matched evaluation on 341 bags

We trained two fresh configurations from the normal photos of all five collections. We ran the screw bag template, profile, damage and color stages on the same photos with the review off and on. Both configurations used seeds 42 and 7. The baseline reproduced the previously recorded scores.

| Measure | Previous, seed 42 | Review, seed 42 | Previous, seed 7 | Review, seed 7 |
|---|---:|---:|---:|---:|
| Logical Dice | 91.800% | 92.103% | 90.928% | 91.240% |
| Structural Dice | 76.523% | 76.523% | 71.506% | 73.613% |
| Combined Dice | 91.512% | 91.811% | 90.613% | 90.918% |
| Mean logical Dice per logical photo | 76.266% | 79.093% | 77.300% | 79.498% |
| Mean combined Dice per defective photo | 70.916% | 72.685% | 71.273% | 72.649% |
| Logical photos with overlap out of 137 | 134 | 135 | 132 | 134 |
| Damaged photos with overlap out of 82 | 68 | 68 | 69 | 69 |
| Healthy alarms out of 122 | 1 | 1 | 8 | 5 |

We compared predicted area, annotated area and overlap per photograph. Eight logical outlines improved at seed 42 and nine at seed 7. No defective photo lost Dice. Logical photo 046 went from zero overlap to 89.21% and 88.77% Dice. Photo 049 went from zero to 88.89% at seed 7.

The second run cleared healthy photos 014, 058 and 073, removing 8,543 falsely marked pixels. This accounts for the entire structural gain. The metric includes healthy false positives. On damaged bags alone, predicted areas and overlap counts were unchanged for every photo. The two runs still missed 14 and 13 damaged bags. The 85% structural target remains open.

## Where the remaining errors occur

We ranked damaged photos by the average of 0.85 times predicted plus reference area, less twice the overlap, across seeds. Photo 068 contains an extra metal assembly and has the largest shortfall. Photos 031 and 020 both show bright material on a threaded surface. On 031 the second run covered 846 of 929 annotated pixels but marked 4,713 pixels in total. On 020 neither run overlapped the damage. These cases motivate learning the normal local appearance along a part and testing whether that can distinguish a small surface change from an inventory error.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --profile-inventory "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

Use `--cell-centerline` for the preceding configuration.
