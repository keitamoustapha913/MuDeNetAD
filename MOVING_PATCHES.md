# Can the network learn an inventory from loose parts?

The [earlier set experiment](SET_LOCALIZATION.md) gave the encoder two landmarks on each screw bag. In the first four training photographs they landed on screw heads. The encoder could never compare the nuts and washers outside those crops. A search for repeated patterns also picked up the five printed recycling symbols on the bag.

## What changed

We now score repeated patches by two properties of normal images. A clear drop from match number *k* to the next match suggests a recurring population of size *k*. A change in the distances between those matches across photos suggests the parts move independently. Sliding or rotating the whole printed strip preserves those distances. We multiply the 20th percentile of the drop by the average standard deviation of sorted pair distances and the square root of the candidate count.

We propose high-contrast patches from the first training image after averaging four quarter-turns, then compare them across the next 32. The search covers four scales and counts from 2 through 16. These choices favor repeated, roughly rotation-symmetric objects. No product names, locations, count targets or part labels enter the fit. Patch discovery uses conventional image matching. A neural encoder then learns which visual differences predict consistent counts across intact sets.

## What the encoder learned

The search selected four matches on bags. We compared the [original crop summaries](moving_patches_results.txt) with [brightness mean and standard deviation in eight radial bands](moving_bands_results.txt). Both use the same centers and the same learned patch radius. The bands preserve brightness changes at different distances from the center. We investigated them after both initial fits failed on validation bag 023 despite finding the four centers.

| Bag result at seeds 42 and 7 | Original summaries | Eight bands |
|---|---:|---:|
| Two of each type in training | 360/360 each | 360/360 each |
| Two of each type in validation | 59/60 each | 60/60 each |
| Logical test photographs with overlap | 0/137 each | 31/137 each |
| Healthy alarms | 0/122 each | 1/122 each |
| Standalone logical pooled Dice | 0% | 2.02% |

Any validation disagreement disables the type rule. After randomly regrouping training parts, the band models produced the two-and-two split on only 19 and 0 validation images. The second control collapsed to one class. The counts alone cannot prove semantic identity.

All [five shuffled discovery orders](moving_order_results.txt) selected four matches with radii of 20 or 27 pixels. Four orders yielded 60/60 validation agreement at both seeds. The fifth yielded 59/60 at both seeds. This sensitivity matters because even one error disables the rule.

The same search found six matches on bottles. The band models touched 35 and 36 logical defects with one healthy alarm each. They scored 10.73% and 11.10% pooled Dice. The search declined boxes, trays and connectors. This is a standalone diagnostic. The five-product inspector is unchanged.

## Reproduction

Use the five dataset directories as shell arguments, beginning with the screw bag directory. Each row is an independent JSON record. The order check permutes which photographs seed discovery and keeps the encoder training order fixed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m moving_patches_check "$@"
python -B -m moving_patches_check --bands "$@"
python -B -m moving_order_check "$1"
python -B -m unittest tests.test_moving_patches
```
