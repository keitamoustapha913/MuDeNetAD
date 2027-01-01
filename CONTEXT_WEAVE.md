# Separating a decision about damage from its outline

The largest complete miss after [the periodic texture review](CONTEXT_RIPPLE.md) was 068. Its two metal pieces touched ordinary components. The two highest ranked rectangles overlapped 1,024 and 1,517 of the annotated pixels. The third neural score was below the healthy validation cutoff of 1.276, so inventory review never saw a separate convincing extra object. We tried looking for unfamiliar material before grouping the image into objects.

## Predicting local measurements

[Weave](context_weave.py) measures brightness, two color differences, variation, correlations between color and brightness, edge direction consistency and fine texture. These 14 features are computed at full resolution and sampled every four pixels. We take every 31st feature vector in each of 360 healthy training photos, standardize the features, add Gaussian noise and train a network to reconstruct the original measurements. Two fits contribute equally to the absolute reconstruction errors. The model learns relationships among the features. The measurements and neighborhood sizes are engineered.

We compare mean and maximum error across features, each averaged over three, seven and thirteen grid points per side. Every score has its own maximum across 60 healthy validation photos. A photo passes the strict review only if all six scores exceed their respective maxima. The peaks can occur in different locations.

## What failed

At width 17 none of the six scores on 068 reached its threshold. The highest reached about 84% of its threshold. The partial warning on 075 also stayed unchanged. A preliminary 33-pixel run failed to flag either. Inspection of the other warnings showed strong responses on several stains with overly wide existing outlines. We therefore tested replacing the outline when the evidence is strong.

With 17-pixel measurements and an Otsu threshold on mean error, allowing any score to trigger reduced pooled structural Dice from 60.757% to 58.102% and flagged two healthy photos. Requiring all six raised it to 61.651% with no healthy alarms. A separate nine-pixel model using all three maximum-error scores and the healthy outline threshold reached 61.965%. These comparisons use practice assignment 31 and earlier seeds 7 and 7. We examined multiple settings on this benchmark.

## Using less context for the outline

For the proposed review, a second pair of networks measures the same features in five-pixel windows. We use mean reconstruction error, keeping connected regions above the healthy validation 99.5th percentile if they reach halfway from that level to the photo maximum. We project the outline onto the original image. The alternatives raise the lower threshold to at least a third of the peak or to an Otsu estimate.

Seeds 42 and 7 raised pooled structural Dice to 62.890% with the healthy threshold. The one-third and Otsu variants reached 59.713% and 61.279%. Changing the seeds to 13 and 29 dropped the first result to 59.243%. On photo 078 the second pair proposed 1,112 correct pixels, replacing 6,634. The first pair left this photo alone.

[ConfirmedReview](context_weave.py) therefore requires a second coarse fit with separate seeds to accept the photo before replacing its prediction. The first fine model supplies the mask. Only the decision to revisit the image is confirmed. Both fits share the same training data and neither checks overlap with the original mask.

## Results on 341 bags

| Outline seeds | Confirmation seeds | Structural Dice | Mean physical Dice | Combined Dice |
|---|---|---:|---:|---:|
| Previous | — | 60.757% | 40.577% | 92.586% |
| 42, 7 | 13, 29 | 62.890% | 43.523% | 92.645% |
| 13, 29 | 42, 7 | 62.741% | 43.511% | 92.643% |
| 3, 19 | 11, 23 | 62.650% | 43.442% | 92.642% |
| 11, 23 | 3, 19 | 62.899% | 43.528% | 92.645% |

The last two fits used fresh seeds after choosing confirmation. All four retained 93.176% logical Dice, zero alarms on 122 healthy bags and 51 of 82 physical overlaps. Across eight earlier configurations and four seed orderings, the gain in pooled structural Dice ranged from 1.874 to 2.358 percentage points.

The first configuration improved 11 individual outlines and worsened 057, where correct pixels fell from 4,843 to 4,254. Overall it removed 9,461 false pixels at a cost of 307 correct pixels. These changes improved precision while reducing recall. No additional physical misses were recovered. This optional review still falls short of 85% structural Dice and has only been checked on these development bags.

## Reproduction

Run in the vision environment from the repository root. The live checker records all primary proposals. The report uses the other fit's proposal keys to verify confirmation and replaces counts on fixed earlier predictions. This comparison checks decisions and aggregate pixel counts, not mask identity. The report includes single-fit controls for each seed pair.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=.artifacts/cross/screw_bag
for width in 17 9
do
    python -B -m context_weave_check "$root" "$width" | cmp - "context_weave_$width.txt" || exit 1
done
for tag in live alternate repeat other
do
    python -B -m context_weave_live "$root" "$tag" | cmp - "context_weave_$tag.txt" || exit 1
done
python -B -m context_weave_report
python -B -m unittest tests.test_context_weave tests.test_context_ripple
```
