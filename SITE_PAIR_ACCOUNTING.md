# How do we tell an extra part from a false length warning?

After the [size experiment](SITE_TEMPLATE_RADIUS.md), the first model marked 45,590 pixels on healthy bags. The second marked 73,147. Three and four of these warnings respectively came from the length network highlighting both elongated parts. The first question was whether an independent inspection could find the expected pair.

The [new review](normal_parts/site_pair_accounting.py) reuses the [contour comparison](SITE_CONTOUR_INVENTORY.md) with the current recurring parts. We compare the inventory prediction with the length detector's local mask before later corrections. A review requires identical masks at that point and an unchanged predicted area downstream. Equal areas alone cannot prove identical pixels after subsequent stages.

## Finding what remains

Every eighth training photo supplies contours at multiple brightness levels. Two lengths recur across orientations, 115 and 171 pixels here. We require agreement at three or more levels for each length. This found pairs on 35 of 45 sampled training images and 50 of 60 validation images. Clearing an alarm whenever a pair was visible removed nine genuine logical hits in each run. A third part can still be present.

We use the detected compact centers and segments to label likely material. A neural classifier learns the brightness and texture of those examples compared with distant background. We then cover the expected parts and measure the largest connected patch of unexplained material. Extending the search beyond the training centers initially captured printed markings near the edge. Restricting it to the convex hull of those centers reduced the largest such response on healthy test bag 087 from 637 to 16 grid cells in the first run.

The review clears a disputed length warning only when the unexplained area is at or below the 95th percentile of healthy validation examples with a confirmed pair. The limits were 34.1 and 26.5 cells. This retained all nine logical hits at both seeds. It also cleared a true damage warning in each run.

## Recovering broken edges

For empty or newly cleared predictions we sample brightness outward from the compact centers and reuse the [sector completion network](SITE_SECTOR_COMPLETION.md). It learns by seeing healthy parts with randomly erased sections. Two weak validation matches produced apparent gaps of 31 and 87 directions out of 128, making the calibrated check ineffective. We now calibrate this check on the 56 validation bags whose fourth candidate exceeded the learned contrast cutoff. This lowers the minimum continuous gap to eight directions. A blind test is needed to evaluate this selection rule.

## Results on 341 bags

Pairs give seeds 42 and 7. A hit requires at least one correct pixel.

| Review | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean structural Dice (%) | Structural hits / 82 |
|---|---:|---:|---:|---:|---:|
| Incoming | 93.742 / 89.839 | 47.731 / 41.288 | 92.952 / 88.973 | 41.178 / 39.765 | 50 / 49 |
| Clear on pair alone | 93.952 / 90.314 | 55.619 / 54.784 | 93.253 / 89.653 | 40.617 / 39.192 | 48 / 46 |
| Also check unexplained material | 93.999 / 90.270 | 56.098 / 52.619 | 93.281 / 89.495 | 41.170 / 39.761 | 49 / 48 |
| Also inspect broken rims | 93.999 / 90.270 | 56.407 / 53.230 | 93.285 / 89.503 | 43.544 / 43.989 | 52 / 53 |

Healthy alarms fell from 6 / 5 to 3 / 1 out of 122 bags, totaling 7,226 / 4,551 marked pixels. Logical hits stayed at 117 / 109 of 137. Much of the pooled structural gain came from removing false positives. At seed 7 the pair-only control scored higher on pooled structural Dice but lost nine logical hits and localized fewer damaged products.

## Reproduction

The initial replay refitted the length detector, used prior pixel counts and compared the new stage with a separate in-memory prototype. The other four collections retained their earlier counts. The model still uses shape assumptions and manually chosen decision rules. Test failures informed these experiments.

A fresh command-line run from the screw-bag directory reproduced all four pair comparison columns at both seeds, including the incoming size measurements.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.site_inventory_route --pair-accounting \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{splicing_connectors,pushpins}
```

## Localizing extra material

The first check only used unexplained material to decide whether to retain a length alarm. That discarded useful location information. We now compare using the material itself as a prediction and also highlighting a matching part when the length detector reports an inventory disagreement.

Only a confirmed pair with a sufficiently strong compact inventory can trigger this check. We require more unexplained material than the largest patch on healthy validation images meeting those criteria, 100 / 95 grid cells. For existing predictions only unresolved length warnings qualify. A rim correction keeps priority. We expand the largest connected patch to the original image size and close small gaps.

When a length warning is active and the patch spans between 65% of the shorter expected length and 115% of the longer one, we also outline the observed part of the closest length. For example, two matching long parts can both explain a duplication. With no previous warning, only the unexplained material is highlighted. The extent tolerances and partner width are design choices. A similar-sized foreign object can still be mistaken for a duplicate.

| Review | Logical Dice (%) | Mean logical Dice (%) | Structural Dice (%) | Mean structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|---:|---:|
| Rim review | 93.999 / 90.270 | 66.317 / 61.297 | 56.407 / 53.230 | 43.544 / 43.989 | 93.285 / 89.503 |
| Unexplained patch alone | 94.125 / 90.494 | 65.493 / 60.772 | 61.843 / 59.871 | 49.132 / 48.642 | 93.504 / 89.899 |
| Partner on length warnings only | 94.287 / 90.663 | 67.253 / 62.539 | 57.882 / 57.564 | 43.918 / 44.855 | 93.614 / 90.036 |
| Partner and new local warnings | 94.287 / 90.663 | 67.253 / 62.539 | 61.843 / 59.871 | 49.132 / 48.642 | 93.664 / 90.065 |

The final review changed nine logical outlines per seed. The number of logical hits stayed the same. Physical overlap rose from 52 / 53 to 59 / 58 of 82 damaged bags, with no additional healthy alarms. The remaining 23 / 24 complete misses include damage to familiar parts that the inventory explanation can hide.

Replace `--pair-accounting` with `--extra-material` in the command above. The first output column is the size experiment. The remaining four follow this table. The new stage was refitted and all four columns matched the prototype on each of 341 bags in both runs. The five-product comparison reuses prior counts for the unaffected collections.
