# Learning to recognize narrow surface damage

A small cut often has a shadow along one side and a brighter edge along the other. We taught one network to recognize that pattern on both groups of fruit discovered inside breakfast boxes. It recovered a different missed defect in each run. **Neither new detection was repeated by both runs.**

## Training on healthy items

The [earlier surface network](SHARED_SURFACE_SWAP.md) learned by copying patches between images. Here the network practiced on narrow marks with varying length, width, angle and curvature. The generator softened the edges, changed the color inside the mark and added uneven shading across it. Each edit supplied its own training mask.

The shared network trained for 800 updates on 288 crops from 96 healthy photos. It saw the items in both groups together. At inspection time it averaged its predictions across four rotations. We kept the earlier connected-region outline method and applied this check only to photos without an existing warning.

## Deciding which warnings to trust

A naturally dark crease can look like damage. For each pixel the detector asks two questions.

1. Is this warning stronger than any response on the healthy training and validation crops across all groups?
2. After subtracting the usual response at this position in this group, is the difference greater than every such difference in the group's healthy crops?

The average response comes from training crops alone. Both checks must pass at the same pixel. Only connected areas with positive smoothed scores around accepted pixels contribute to the outline.

## What changed on real photos?

| Run | Recovered box | Defect pixels | Marked pixels | Correct pixels | Dice on recovered photo |
|---|---|---:|---:|---:|---:|
| 42 | 055 | 678 | 514 | 452 | 75.84% |
| 7 | 074 | 513 | 481 | 336 | 67.61% |

Each run changed one mask out of 275. Mean structural Dice over the 90 damaged boxes rose from 62.490% to 63.333% and from 59.201% to 59.952%. Both runs preserved all logical and healthy predictions.

| Warning rule | Damaged boxes reached out of 90 | Healthy alarms out of 102 | Pooled structural Dice |
|---|---:|---:|---:|
| Previous inspector | 75 / 71 | 1 / 3 | 88.521 / 88.068% |
| Peak within each group | 77 / 73 | 5 / 4 | 88.512 / 88.056% |
| Peak across all groups | 76 / 72 | 1 / 4 | 88.536 / 88.059% |
| Difference from typical response | 77 / 73 | 3 / 3 | 88.515 / 88.074% |
| Both checks together | 76 / 72 | 1 / 3 | 88.536 / 88.076% |

Each pair shows seeds 42 and 7. A single correct pixel counts as reaching a box. For example, the difference check reached an additional defect on box 013 but covered very little of it. Requiring agreement gave up that hit. The remaining 14 and 18 misses include damage outside the selected items.

The cut generator and agreement rule were designed after examining benchmark failures. This is a retrospective result. The network learns the appearance of damage, while the choice of edits and how to accept warnings remain hand-designed. Only breakfast boxes qualified for this check.

## Verification and reproduction

We refit both networks from the original healthy photos using saved [previous predictions](SHARED_LANDMARK_FILTER.md). We compared all 550 box masks with a separate replay from saved pilot scores and recounted all five methods. The other four products retained their archived scores after checking eligibility on healthy examples.

The [seed 42](shared_fissure_42.txt) and [seed 7](shared_fissure_7.txt) reports use the [same column definitions](SHARED_INNER_LANDMARK.md#reproduction). To recompute eligible prior predictions too, run from the project root.

```bash
set -eo pipefail
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_fissure_report "$seed" ~/Downloads/juice_bottle \
    .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} \
    | diff -u "shared_fissure_${seed}.txt" -
done
```
