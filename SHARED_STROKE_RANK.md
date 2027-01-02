# Why did the inspector miss a nail it could see?

On breakfast box 031 the [thin object network](SHARED_FILAMENTS.md) traced a nail in both runs. The second run discarded it because healthy packaging edges also produced strong responses. Rotating that photo through four quarter turns kept a positive signal on the nail in every view. On photos 005 and 009 no orientation produced a positive score on the defect in run 42. This pointed to two separate problems. A better filter could help 031. It cannot retrieve a mark the network never proposed.

## Teaching the filter

We reused the existing thin object network. Only a previously empty prediction can change.

1. Insert four artificial strokes in random crops from each of the first 96 healthy training photos. Find connected marks of at least eight positive cells on the network's half-resolution output.
2. Measure the shape and network response of each mark. Compare its colors with both sides of the mark at three distances proportional to its estimated width. A thin object can interrupt a similar background on both sides. A packaging edge can separate two different surfaces.
3. Label a mark as a stroke when more than half of it overlaps the artificial edit. Include marks from the 96 original photos as negative examples. Train a small network with 22 inputs and 16 hidden units for 200 updates.
4. Multiply the predicted probability by the sum of positive scores divided by the variance across the mark's short axis. That variance includes the within-pixel variance of 1/12, so a one-cell line has a finite score. Require a result above every mark observed on the 351 healthy training and 62 healthy validation photos.

The network learns the appearance check. The width weighting and the synthetic stroke generator are hand-designed. We compared several weighting rules and inspected benchmark errors during development. These results are retrospective.

## What changed?

The first run already detected 031. The second now highlights 416 pixels, including 400 of its 675 defective pixels. Dice on that photo rose from zero to **73.33%**. The other 549 predictions across the two runs were identical to the [previous box results](SHARED_SPLIT_PAIRS.md). Only the existing breakfast box branch supplied a thin object network. The other four products keep their previous results.

| Check | Physical hits out of 90 | Healthy alarms out of 102 | Mean structural Dice per photo |
|---|---:|---:|---:|
| Previous | 83 / 81 | 1 / 1 | 70.991 / 68.020% |
| Sum of scores | 83 / 81 | 2 / 1 | 70.991 / 68.020% |
| Sum divided by width variance | 83 / 81 | 2 / 1 | 70.991 / 68.020% |
| Learned probability alone | 83 / 81 | 1 / 2 | 70.991 / 68.020% |
| **Combined check** | **83 / 82** | **1 / 1** | **70.991 / 68.835%** |

The pooled structural score changed from 88.983% to 88.997% in run 7. A single small defect contributes little to the total pixel count. Combined Dice rose from 87.751% to 87.754%. Logical results stayed unchanged.

### A separate exercise with artificial strokes

We made four new edits per healthy validation photo. The table gives mean Dice on 248 edits per seed, measured at the network's output resolution. The unedited photos also contributed to calibration.

| Check | Seed 42 | Seed 7 |
|---|---:|---:|
| Sum | 12.477% | 18.268% |
| Width weighting | 14.942% | 34.637% |
| Learned probability | **58.053%** | 52.917% |
| Combined | 52.946% | **54.988%** |

Width weighting cost some simulated accuracy in the first run. The combined check improved on both non-neural scoring rules in both runs. The real improvement is limited to one previously missed photo in one run. Seven and eight damaged boxes still have zero overlap.

## Reproduction

We retrained the original stroke segmenter on healthy boxes, fitted the new classifier and used cached upstream predictions. A separate fit from saved candidate measurements reproduced the summary scores. The report checks the previous results and compares all methods on all 275 photos. To regenerate upstream predictions as well, use the five roots in evaluation order.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_stroke_rank_report \
    "$seed" ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors}
done
```

[Run 42](shared_stroke_rank_42.txt) and [run 7](shared_stroke_rank_7.txt) give seed, collection, method, logical Dice and hits, structural Dice and hits, combined Dice, healthy alarms and mean structural Dice. Stroke rows give seed, exercise, method, number of edits, hits and mean Dice.
