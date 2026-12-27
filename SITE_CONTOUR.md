# Checking both lengths across brightness levels

After the [stain experiment](SITE_PIGMENT.md), some normal components still appeared too short when the endpoint detector followed the wrong direction. On healthy bag 025, two contours close to the usual lengths appeared at nine and eleven different brightness levels. The original warning covered 1,266 pixels.

## Learning the check

We reuse the elongated contours and length modes discovered by the mobile inventory. For each recurring size, the training photographs determine typical length and width and their median absolute deviations. Each brightness level contributes at most one vote, weighted by agreement with both dimensions. A small neural network receives the total and the three strongest votes. It practices distinguishing the learned sizes from alternatives shifted by half the gap between them. The original examples can include occluded parts, so these training labels are noisy.

On 60 healthy validation bags the network accepted both sizes in 50 images per run. It accepted at least one shifted size in 1 and 2 images. These are synthetic controls.

The check can clear a surviving length warning or a local warning that the other run did not raise. Both sizes must score above zero. The [paired landmark detector](MOBILE_EXTENT.md) can veto clearing if it sees evidence for an additional part. The scope and veto are engineered. A genuine local defect might coexist with two normally sized parts.

## Results

| Screw bags, seeds 42 / 7 | Structural Dice | False alarms out of 122 | Logical misses out of 137 |
|---|---:|---:|---:|
| Previous | 82.29 / 81.54 | 7 / 6 | 5 / 4 |
| One full vote per size | 83.49 / 82.59 | 1 / 1 | 5 / 4 |
| Neural check without extra-part veto | 83.67 / 83.72 | 0 / 0 | 7 / 6 |
| Only length warnings with veto | 83.49 / 82.51 | 1 / 2 | 5 / 4 |
| Both sources with veto | **83.49 / 83.72** | **1 / 0** | **5 / 4** |

Only healthy predictions changed in the final replay. Mean Dice on damaged products stayed unchanged, including six structural misses per run. Across all five products the false alarm count fell from 15 to 9 of 575 in each run. Both still pass 14 of 15 pooled thresholds.

The live check takes the original length masks from both runs, the current fine and micro masks, the frozen other prediction and the current extra-part score. It checks mask equality. Replay infers candidate identity from equal positive areas, which can coincide. The two runs share evidence and are not independent replications. Benchmark errors informed the selection policy.

Run `python -m normal_parts.site_contour_results` for the comparisons and `python -m normal_parts.site_contour_check BAG_ROOT` to refit. Both fresh fits reproduced all 341 scores per run and the validation counts.
