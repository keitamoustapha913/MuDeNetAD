# Can the network learn useful regions across five products?

The [earlier study](SHARED_DENSE_ATTENTION.md) divided every product into sixteen rectangles. A rectangle can cut a label in half or mix food from two compartments. We asked a network to group patches that help predict each other's appearance, with one set of grouping weights across all five products.

**The learned groups improved reconstruction of healthy photos on every product.** Using those regions to compare colors at exact locations still missed many defects. Comparing the amount of each color in a group improved logical localization, especially on breakfast boxes. False alarms on pushpins remain a major problem. These experiments are separate from the main inspector.

## How the groups form

Imagine covering half the patches on a healthy photo. Each visible patch contributes color to its groups. Each hidden patch tries to recover its color from the group averages. The network gets feedback on how close its guesses were.

- We give the [grouping network](normal_parts/shared_dense_slots.py) each patch's normalized location, mean color and color variation from 48 healthy photos. A second set of 48 healthy photos supplies the reconstruction targets. Product names and annotations are absent from the model inputs.
- Each update samples up to 1,024 positions and eight target photos. We randomly hide about half the positions. The model learns to reconstruct their colors and coordinates. Including coordinates encourages nearby patches to stay together. The network cycles through the products for 800 updates.
- The model distributes each patch among 16 groups, called slots. Six rounds of normalization discourage one group from taking the whole picture. For inspection we compute the descriptors on all 96 healthy photos and assign each position to its highest scoring group.
- The number 16 is fixed to match the previous grid. Groups may contain disconnected areas. The assignments are fixed across photos of a product. They cannot follow a moving screw or identify which individual screw is missing.

## Did the network learn anything useful?

On previously unseen healthy validation photos we hid alternating cells in a checkerboard, predicted them from visible group members, then reversed the mask. Lower root mean square error on the 0–255 color scale is better. Each pair shows seeds 42 and 7.

| Product | Fixed grid | Untrained network | Shared network | Product excluded from grouping training |
|---|---:|---:|---:|---:|
| Juice bottle | 39.11 | 29.18 / 33.96 | 21.14 / 21.23 | 25.80 / 24.58 |
| Breakfast box | 64.51 | 41.63 / 39.44 | 29.90 / 29.57 | 39.56 / 39.38 |
| Screw bag | 34.10 | 26.77 / 26.03 | 23.78 / 23.67 | 26.09 / 25.57 |
| Pushpins | 34.60 | 29.69 / 29.36 | 27.90 / 27.95 | 28.25 / 28.13 |
| Splicing connectors | 46.05 | 45.12 / 45.23 | 43.97 / 43.70 | 45.07 / 44.61 |

The [grouping checks](shared_dense_group_check.txt) also include clustering by coordinates, typical appearance or correlated changes across training photos. Simple appearance clustering nearly matched the trained network. The shared network's adjusted Rand index between runs ranged from 0.34 to 0.57. This measures whether the same patches stayed grouped after allowing for renamed slots. A score of one would indicate identical groupings. Good reconstruction alone does not establish that the groups represent physical components.

## What happens on defective photos?

We use the same test photos and scoring as the earlier study. A hit means at least one correct pixel on a defective photo. Healthy alarms count good photos with any prediction. Mean logical Dice gives each logical photo equal weight and includes misses. The validation threshold is the highest score on any healthy validation photo, and the outline grows down to half that threshold.

First we kept the earlier location-by-location scoring. We used the other groups to weight healthy reference photos, then estimated plausible colors at each hidden location. The [clustering controls](shared_dense_regions.txt) and [neural results](shared_dense_slots.txt) all use learned reference weights below.

| Grouping | Logical hits of 561 | Physical hits of 432 | Healthy alarms of 575 | Mean logical Dice |
|---|---:|---:|---:|---:|
| Fixed 4 × 4 grid | 86 / 107 | 70 / 82 | 12 / 17 | 9.40 / 11.46% |
| Coordinate clustering | 84 / 106 | 72 / 82 | 18 / 19 | 9.07 / 11.10% |
| Appearance clustering | 74 / 80 | 73 / 71 | 18 / 10 | 8.05 / 8.92% |
| Variation clustering | 71 / 73 | 66 / 68 | 11 / 10 | 7.74 / 8.26% |
| Shared network | 74 / 94 | 70 / 80 | 16 / 16 | 8.31 / 10.22% |
| Product excluded | 81 / 95 | 67 / 76 | 15 / 14 | 8.96 / 10.18% |

Exclusion applies to the grouping network only. The target's healthy photos still supply descriptors, the palette, reference examples, relationships and calibration. This tests transfer of grouping weights with healthy target data.

## Comparing amounts within a region

Food pieces can move around inside a compartment while the total amount stays similar. We therefore [measured the proportion of each color](normal_parts/shared_dense_balance.py) within each group. Excess colors are highlighted where observed. For a shortage, the model highlights positions where the missing color usually appears.

We take square roots of color proportions before comparing them. Typical differences come from healthy training photos, excluding each photo from its own references. We compare uniform reference weights with weights predicted from the other groups. Both methods use the same 32-color palette, smoothing and outline rule.

| Regions and reference weights | Logical hits | Physical hits | Healthy alarms | Mean logical Dice |
|---|---:|---:|---:|---:|
| Grid, uniform | 145 / 148 | 61 / 70 | 77 / 72 | 14.04 / 13.12% |
| Learned groups, uniform | 177 / 191 | 73 / 87 | 56 / 68 | 18.44 / 19.04% |
| Grid, predicted | 144 / 150 | 63 / 68 | 67 / 74 | 14.79 / 14.15% |
| Learned groups, predicted | 159 / 192 | 88 / 88 | 62 / 70 | 17.28 / 19.51% |

With the same reference weighting, learned groups improved hits and reduced healthy alarms relative to the grid in both runs. The [per-product results](shared_dense_balance.txt) show why aggregate results need care. With predicted weights the learned groups found 30 / 34 logical breakfast boxes without any healthy box alarms. They found only 0 / 1 logical screw bags. Pushpins accounted for 60 healthy alarms in each run.

## Do more healthy calibration photos fix pushpin alarms?

We [repeated the comparison](shared_dense_balance_extra.txt) with the next 96 healthy training photos per product added only to the threshold calculation. With learned groups and predicted weights, healthy pushpin alarms stayed at 60 of 138 in both runs. Across all products, logical hits fell to 153 / 167 and physical hits fell to 79 / 64. Adding these examples to a single maximum threshold did not solve the problem. A useful next test would determine which groups drive the healthy pushpin warnings and whether the same groups move or change color together.

## Reproduction

Run in the project environment from the repository root. Keep the product order fixed because training cycles through the supplied collections. The grouping check uses the same first 96 healthy photos as the detector. Its validation reconstruction error differs from the validation errors in the localization reports, where whole regions are hidden and predicted from other regions.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for study in regions slots group_check
do
    python -m normal_parts.shared_dense_"$study" "${roots[@]}" > "$study.txt"
    diff -u "shared_dense_$study.txt" "$study.txt"
done
python -m normal_parts.shared_dense_balance 0 "${roots[@]}" > balance.txt
python -m normal_parts.shared_dense_balance 96 "${roots[@]}" > balance_extra.txt
diff -u shared_dense_balance.txt balance.txt
diff -u shared_dense_balance_extra.txt balance_extra.txt
```

All 35 grouping checks reproduced from the original photos. Experiments used healthy training data, with test annotations reserved for scoring. Benchmark feedback informed development, so the results remain retrospective.
