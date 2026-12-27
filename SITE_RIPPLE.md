# Learning which patch measurements belong together

The [local color check](SITE_DELTA.md) recovered no missed screw-bag defects. At seed 42 the three largest structural errors on bags were extra objects with 5,876, 4,985 and 4,957 marked pixels. Each prediction was empty. A dark screw can share its color with the background while having much more regular fine detail.

## Training on deliberate mismatches

Use the existing normal-only route for repeated objects whose positions vary. Only screw bags qualified. At five-pixel intervals, summarize each 15 by 15 patch in four groups.

- Brightness includes its average, extremes and standard deviation.
- Color includes signed and absolute differences of red and blue from green.
- Texture includes fine and coarse residuals, edge strength and orientation coherence.
- Position is the patch center.

Sample every second grid row and column for training. Standardize the 14 measurements from the 360 normal photos. In each batch, make a second copy of each example and swap a randomly chosen group with the preceding example. A neural network with two 64-unit hidden layers learns to recognize these artificial mismatches. This lets it learn when familiar individual properties are unusual together. A mismatched example can still be plausible, so the training signal is noisy.

Fit twice with seeds 42 and 7. Smooth each network's positive anomaly response and divide by its maximum on 60 normal validation images. Average the two maps. For each connected region above 0.25, sum the amount by which it exceeds 0.25. Keep the region with the largest sum and threshold its resized map at a quarter of the full map's peak.

## Choosing the outline

Measure the peak, the strongest averages in 9 and 19 grid-cell squares and the largest connected sum. Normalize each by its maximum on validation photos. A single high value can signal a problem. The wide average found the dark screw in photo 067 even though the peak was only 0.69 times its normal maximum.

Require the strongest ratio to exceed 1.05. Fill empty masks. For existing masks require the peak ratio above one as well. Expand only if the medium ratio exceeds the peak ratio and the proposed area is less than double the old one. Shrink only when the broad ratio is below one and the proposed area is less than half the original. These are engineered checks informed by benchmark errors. Their area comparison does not imply the old and new predictions overlap.

## Results on screw bags

Pairs give upstream seeds 42 and 7. Both use the same two newly fitted networks. The first four alternatives use the validation maximum without a margin.

| Policy | Structural Dice (%) | Mean per damaged bag (%) | Complete misses of 82 | Good alarms of 122 |
|---|---:|---:|---:|---:|
| Previous | 54.52 / 53.22 | 30.58 / 32.01 | 46 / 44 | 9 / 12 |
| Peak only on blanks | 55.31 / 53.64 | 31.60 / 32.79 | 44 / 43 | 9 / 12 |
| Broad only on blanks | 55.53 / 54.21 | 31.48 / 32.91 | 45 / 43 | 10 / 13 |
| Any score on blanks | 56.29 / 54.62 | 32.50 / 33.69 | 43 / 42 | 10 / 13 |
| Replace whenever any score fires | 46.36 / 45.69 | 29.27 / 30.65 | 44 / 42 | 10 / 13 |
| Size checks without margin | 57.97 / 56.17 | 33.87 / 35.04 | 42 / 41 | 10 / 13 |
| Size checks with 5% or 10% margin | 58.73 / 56.87 | 33.87 / 35.04 | 42 / 41 | 9 / 12 |

The margin removed a 3,293-pixel false alarm on good bag 040. Both runs recovered photos 014, 067 and 076 and improved outlines on 003 and 006. On 067 the new mask covered 3,172 of 4,957 marked pixels in 3,676 predicted pixels. On 062 the first run recovered only 640 of 5,876 marked pixels. The second kept an unrelated 444-pixel warning. Both still missed 068 completely.

All five products together reached 77.34 / 77.12% pooled structural Dice and 43.71 / 44.31% mean structural Dice. Logical predictions and the other four products were unchanged. Both runs still pass 11 of 15 pooled targets. Blind testing remains necessary.

## Reproduction

Supply the five data directories as a Bash array named roots. The second command replays saved measurements without image access.

```bash
python -m normal_parts.site_ripple_check "${roots[@]}"
python -m normal_parts.site_ripple_results
python -m unittest tests.test_site_ripple
```

A fresh fit through the live inspector matched all 682 decisions and changed pixel counts across both sets of prior areas. The check used masks with the saved sizes as placeholders for earlier stages and recounted each changed prediction against the annotations.
