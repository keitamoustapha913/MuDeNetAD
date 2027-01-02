# Can the inspector learn how many objects belong in a photo?

The [color coverage model](SHARED_DENSE_TONES.md) missed most logical pushpin defects. A patch of color could move within a learned region without changing its total coverage enough to trigger a warning. We tested whether recurring objects could teach the inspector where to check for missing or extra material.

**The experimental inspector discovered 15 pushpin positions and reached 82.78% / 82.73% pooled logical Dice.** The count was never supplied. Most of the gain is explained by checking occupancy. A simple color measurement matched the number of logical hits and achieved slightly higher pooled Dice. The main inspector stays unchanged.

## Learning the inventory

1. **Find a useful way to separate objects.** A small neural network learns to reconstruct healthy colors after random brightness changes. We trained one network on the first 96 healthy photos from each of the five products. Each of its 12 internal signals gives a different way to separate foreground and background. We try both sides of an automatically estimated Otsu threshold.
2. **Look for a repeated count.** Count connected regions containing at least two cells and at least a quarter as many cells as the largest region. Keep counts of two or more that recur in at least 80% of training photos and 80% of healthy validation photos. Choose the most consistent candidate by number of matching photos, breaking ties in favor of a larger count. These are manually designed selection rules.
3. **Learn expected positions.** Match detected centers one-to-one across healthy training photos with the chosen count, updating the typical positions after each round. Each location belongs to the nearest learned center. Foreground regions move with the photograph while the expected positions stay fixed.
4. **Measure occupied area.** Divide each site's foreground area by its training median. Learn the smallest and largest relative areas across all healthy training and validation sites. Highlight an entire site when too little material is present, and just the foreground when too much is present.

The [first comparison](shared_dense_route.txt) uses a grid with an 80-cell long edge. The shared network found 15 objects in 93 / 88 of 96 training and 67 / 59 of 69 validation pushpin photos. On breakfast boxes it found three regions, with different typical sizes. No candidate met the stability requirement on bottles, screw bags or connectors.

We use occupancy when the healthy area ranges of all sites overlap, evidence that the positions can contain similarly sized objects. Otherwise we retain the earlier color coverage model. Only pushpins qualified in both runs. The network receives no product names or supplied geometry.

## Why recheck at a larger size?

The [resolution experiment](shared_dense_detail.txt) kept the original color decision and increased the long edge from 80 to 320. In the second run it still found 15 objects in only 27 of 96 healthy training photos. Counting centers then flagged 133 of 138 healthy test photos. Switching to area alone reduced false alarms to five but logical Dice fell to 44.28%.

The [revised detector](normal_parts/shared_dense_refine.py) requires the same count to pass both healthy checks at the inspection resolution. It compares three measurements in order. The first is a channel of the shared network. The second measures the distance between the network's representation of a patch and that of a neutral gray patch with the same average intensity. The third uses the difference between the maximum and minimum color channels. Selection uses only the number of healthy matches, keeping the first candidate in a tie.

The individual channel failed the second run's check and was rejected. Both contrast measurements found 15 positions in all 96 training and 69 validation photos in both runs. The tie rule selected neural contrast.

## What improved on pushpins?

The [recheck results](shared_dense_refine.txt) use seeds 42 and 7. A hit requires at least one correctly highlighted pixel. Pooled Dice gives large defects more influence. Mean Dice gives each logical photo equal weight, including misses.

| Method | Logical hits of 91 | Healthy alarms of 138 | Pooled logical Dice | Mean logical Dice |
|---|---:|---:|---:|---:|
| Previous color coverage | 9 / 13 | 8 / 8 | 7.50 / 9.05% | 2.08 / 4.90% |
| Untrained network, coarse occupancy | 76 / 77 | 2 / 4 | 82.35 / 82.25% | 63.34 / 64.37% |
| Shared network, coarse occupancy | 78 / 72 | 9 / 6 | 81.89 / 79.71% | 63.79 / 56.96% |
| Simple color contrast, rechecked | 78 / 78 | 3 / 3 | 82.94 / 82.94% | 68.10 / 68.10% |
| Selected neural contrast, rechecked | 78 / 78 | 3 / 2 | 82.78 / 82.73% | 67.53 / 67.31% |

Pooled combined Dice reached 81.30% / 81.25%. Physical damage remains poorly localized, with only 10 / 9 hits out of 81 and pooled structural Dice of 10.26% / 9.28%. An intact amount of material can still have a damaged surface.

## Impact across all five products

The table combines the selected pushpin rows with the unchanged coverage results for the other four products. All gains in this comparison come from pushpins.

| Measurement | Color coverage | With occupancy recheck |
|---|---:|---:|
| Logical hits of 561 | 159 / 185 | 228 / 250 |
| Physical hits of 432 | 65 / 81 | 72 / 86 |
| Healthy alarms of 575 | 11 / 14 | 6 / 8 |
| Mean logical Dice | 18.23 / 20.56% | 28.85 / 30.69% |
| Mean structural Dice | 8.98 / 10.66% | 10.06 / 11.72% |
| Mean combined Dice | 14.21 / 16.25% | 20.68 / 22.43% |

The shared experiment still cannot count freely moving objects in screw bags. The next question is whether matching individual objects by appearance and shape can remove the reliance on fixed positions. This benchmark guided development. Independent evaluation is still necessary.

## Reproduction

Run in the project environment from the repository root. Keep the product order fixed. The route report compares color coverage, simple contrast, untrained and trained networks, their union with coverage for the shared model, and the area-range selection rule. Inactive object checks fall back to coverage. The detail and refine reports only score the relevant products, with coverage markers for the others in the refine report.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for study in route detail refine
do
    python -m normal_parts.shared_dense_"$study" "${roots[@]}" > "$study.txt"
    diff -u "shared_dense_$study.txt" "$study.txt"
done
```
