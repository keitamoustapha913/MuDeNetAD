# Completing automatic predictions on connectors

The [earlier diagnostic](COMPLETION_TRANSFER.md) provided part of each annotation. Here the network receives the actual integrated warning, including any incorrect pixels. We refit the integrated inspector at seed 42, collected all 312 connector predictions and checked the three pixel counts on every photograph against the paired run. The [comparison](completion_compare.py) verified the compressed predictions again and evaluated all treatments on the same images. Training used simulated marks on good images from all five collections. The starting masks and training seed were fixed.

## Results

The [automatic measurements](completion_connector_results.txt) include 119 normal, 108 logical and 85 physical photographs. At least one treatment changed the outline on 83 photographs. Empty predictions stayed empty. The last column counts improvements and declines among physically damaged photographs.

| Method | Logical pooled Dice | Physical pooled Dice | Mean physical Dice | Physical gains / losses |
|---|---:|---:|---:|---:|
| Integrated inspector | 95.83 | 89.38 | 73.41 | — |
| Dilation | 95.38 | 84.81 | 69.54 | 21 / 43 |
| Original network at 0.5 | 95.80 | 86.78 | 70.06 | 20 / 40 |
| Original network at 0.9 | 95.83 | 89.07 | 73.12 | 10 / 11 |
| Median healthy response | 95.80 | 86.89 | 70.51 | 20 / 39 |
| Maximum healthy response | 95.81 | 88.05 | 71.69 | 20 / 33 |
| Paired training | 95.82 | 89.04 | 72.85 | 6 / 9 |

Every method reduced mean and pooled physical Dice. Dilation also fell below the 85% pooled target. We kept the original inspector. The paired network's success at preserving intact annotations did not translate to more accurate automatic warnings.

## How much missing damage can a local correction reach?

The [distance diagnostic](completion_distance.py) uses the annotations only to measure the opportunity for improvement. Among 28,027 missed defect pixels, 5,624 lay within one pixel of an existing prediction and 11,160 within three. Another 8,148 were over 16 pixels away, and 2,001 were on images without a prediction.

An ideal correction that adds every missed pixel inside the network's square crop and no incorrect pixels would improve mean Dice by 10.00 points. A perfect correction restricted to three pixels around the original warning would add 6.22 points. These are separate upper bounds. The limitation is partly in selecting additions inside the crop. Increasing the crop alone cannot resolve the false extensions.

The [distance record](completion_connector_distance.txt) gives counts in successive Euclidean distance bands ending at 1, 3, 8 and 16 pixels, then farther pixels and empty cases. The final vector gives ideal gains for the four cumulative radii, annotated components intersecting the prediction, the current crop and all missing pixels on photos with predictions.

## Reproduction

Use the [paired checkpoints](PAIRED_LIVE.md) and [product directories](LIVE_INVENTORY.md). The first command creates a new local archive. Skip it if the verified archive is already present.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
archive=.artifacts/five/completion-42-4.xz
python -B -m completion_masks .artifacts/five/live-both-42 42 4 "$archive" "${roots[@]}"
python -B -m completion_compare 42 "${roots[@]}" --archives "$archive" | cmp - completion_connector_results.txt
python -B -m completion_distance "${roots[4]}" "$archive" | cmp - completion_connector_distance.txt
python -B -m unittest tests.test_completion_distance tests.test_completion_compare
```
