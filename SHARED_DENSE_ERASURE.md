# Learning to recognize missing material across products

The [occupancy experiment](SHARED_DENSE_OBJECTS.md) found 15 recurring pushpin positions but missed 13 logical defects. In those photos the contents could still look normal. One or more dividers had disappeared. Checking how much material each compartment contained could not reliably identify the absent structure.

The earlier [seam study](SHARED_SEAMS.md) used a manually designed comparison between neighboring territories. Here a single convolutional network learns from erasures on all five products. It receives no compartment count, divider coordinates or product names.

## How training works

1. Take the first 96 healthy training photos per product. At half resolution record the 10th, 50th and 90th percentiles of brightness at each pixel. This gives a rough picture of what stays visible when items move.
2. Sample 768 patches of 32 × 32 pixels per product. The network sees each grayscale patch alongside the three reference patches. In 16 of 24 examples per batch, replace a random rectangle with the patch's median brightness plus noise. Mark pixels that differ from both their original value and the usual median by more than 0.24 on a scale from −1 to 1.
3. Train for 600 batches. At inspection time estimate the translation of each image against the median and recompute the reference from aligned healthy training photos. Return the scores to the original coordinates.
4. Group neighboring scores above 0.5. A group must exceed the healthy maxima for both total score above 0.5 and strongest local average over 3 × 3 pixels. Thresholds use the 96 training images and each product's healthy validation set.

The [report](shared_dense_erasure.txt) scores the erasure network separately on all 1,568 test photos. It also checks the previous occupancy detector's eligibility on all five products. Only pushpins qualify. For these trays we use the same translations to align the foreground masks before fitting the occupancy model. We use erasure predictions only on photographs with an empty occupancy warning.

## Pushpin results

Pairs show seeds 42 and 7. A hit requires at least one correctly highlighted pixel. Pooled Dice includes false alarms on healthy trays. Mean Dice gives each logical defect equal weight and includes complete misses.

| Method | Logical hits of 91 | Mean logical Dice | Pooled logical Dice | Healthy alarms of 138 |
|---|---:|---:|---:|---:|
| Original occupancy | 78 / 78 | 67.534 / 67.314% | 82.775 / 82.732% | 3 / 2 |
| Aligned occupancy | 78 / 78 | 67.972 / 67.758% | 83.304 / 83.248% | 2 / 2 |
| Aligned plus brightness difference | 91 / 91 | 73.815 / 73.601% | 83.404 / 83.347% | 2 / 2 |
| Aligned plus excluded network | 84 / 90 | 72.454 / 74.632% | 83.394 / 83.369% | 2 / 2 |
| Aligned plus shared network | 91 / 91 | 79.212 / 78.408% | 83.557 / 83.464% | 2 / 2 |

The brightness control subtracts the brightest observed pixel in a 3 × 3 neighborhood from the healthy 10th percentile and divides by 128. It uses the same component and healthy maximum checks. On the [13 trays with blank logical predictions](shared_dense_erasure_archive.txt) it reached 40.904% mean Dice. The network reached 78.681 / 74.547% and drew a more accurate outline on 13 / 12 trays respectively. This comparison uses one simple brightness rule. It does not establish that a neural network is necessary.

Pooled combined Dice reached 81.978 / 81.876%. The 13 recovered photos had relatively small defects, so they changed the mean more than the pooled score. Physical damage remains poorly localized. Aligned occupancy found 11 / 10 of 81 damaged trays. Erasure review found no additional physical defect and reduced pooled structural Dice from 10.649 / 9.634% to 10.592 / 9.567%. The two learning runs use the same test images.

## Does it transfer?

The excluded network trains on the other four products. The pushpin reference images, occupancy model and healthy calibration still use pushpins. This tests transfer of the erasure network alone. With the original occupancy masks it recovered 6 / 12 of the 13 logical misses. The shared network recovered 13 / 13 in both runs.

In the [quarter-turn check](shared_dense_erasure_archive.txt), we rotated all pushpin images and references at inference, recomputed alignment and calibration, then reversed the predicted masks before applying them to the same frozen occupancy predictions. The network weights stayed unchanged. It recovered 13 / 11 of the 13 missed defects. The second run lost two detections, so rotation robustness remains incomplete.

## Standalone erasure network across all five products

| Product | Logical hits | Physical hits | Healthy alarms |
|---|---:|---:|---:|
| Juice bottle | 15 / 14 | 1 / 1 | 0 / 0 |
| Breakfast box | 0 / 0 | 0 / 0 | 0 / 0 |
| Screw bag | 0 / 2 | 0 / 2 | 0 / 0 |
| Pushpins | 13 / 13 | 0 / 0 | 0 / 0 |
| Splicing connectors | 0 / 1 | 0 / 0 | 0 / 1 |

A fixed reference is less useful when normal contents move freely. Several healthy maxima approach a score of one, leaving little room for a stronger test warning. This experiment provides evidence for missing stable structures on one collection. It leaves the main five-product inspector unchanged. Test failures guided the study and an independent benchmark is still needed.

## Reproduce

Use the research environment from the repository root. Keep the product order fixed. The archive stores the final half-resolution masks. Nearest-neighbor upsampling restores the evaluation shape.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
python -m normal_parts.shared_dense_erasure_report "${roots[@]}" > "$out/report.txt"
python -m normal_parts.shared_dense_erasure_archive "$out" "${roots[@]}" > "$out/audit.txt"
diff shared_dense_erasure.txt "$out/report.txt"
diff shared_dense_erasure_archive.txt "$out/audit.txt"
for seed in 42 7
do
  cmp "shared_dense_erasure_pushpins_${seed}.txt.xz" "$out/shared_dense_erasure_pushpins_${seed}.txt.xz"
done
python -m unittest tests.test_shared_dense_erasure
```
