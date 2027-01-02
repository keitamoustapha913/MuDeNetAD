# Can the experimental inspector recognize a torn package?

Three torn bags accounted for 69,778 of 237,138 incorrectly marked or missed pixels on damaged bags in the second [endpoint run](SHARED_DENSE_EXTENT.md). The inspector sometimes highlighted a large area inside a bag when only a small piece of its edge was missing. Adding the missing piece to that prediction would leave most of the error in place.

## How we taught it to find a cut

The [network](normal_parts/shared_dense_silhouette.py) sees the outline of a product against the background. We estimated the usual outline from 96 healthy training photos and made 1,600 practice patches. On most patches we erased an oval of varying size and orientation near the edge. The network learned to draw the part we erased. We kept some patches intact so it could practice leaving them alone.

The network sees the current outline at quarter resolution, the average, minimum and maximum healthy coverage, and the distance inside or outside the usual edge. We average its predictions across four rotations before converting them to probabilities.

## Which warnings should replace an earlier prediction?

- **Unguarded** replaces the old prediction when a small neighborhood scores higher than any in the 96 training and 60 validation photos.
- **Footprint** replaces it only if a thick patch of background appears inside an area covered in every training photo. The [existing check](normal_parts/shared_rimloss.py) uses healthy validation images to estimate how much variation to allow.
- **Profile** also considers a weaker warning when the earlier prediction was empty. A [second network](normal_parts/shared_border.py) trained on simulated edge losses and a check for an unusual bend must flag the same side.
- **Connected** extends the footprint or profile warning with touching regions predicted by the new network. **Union** keeps the old prediction as well.

Only screw bags qualified for the earlier inventory route across the five products. These comparisons use its frozen predictions. They leave the main five-product inspector unchanged.

## Results on 341 bags

Pairs show [seed 42](shared_dense_silhouette_42.txt) and [seed 7](shared_dense_silhouette_7.txt). A hit means at least one correct pixel. A complete miss contributes zero to the mean over damaged photos.

| Method | Physical hits out of 82 | Mean structural Dice | Pooled structural Dice |
|---|---:|---:|---:|
| Previous | 38 / 34 | 28.583 / 25.078% | 37.475 / 26.729% |
| Unguarded | 40 / 37 | 28.127 / 25.232% | 32.454 / 27.467% |
| Footprint | 45 / 41 | 35.643 / 32.751% | 44.172 / 38.628% |
| Profile | 48 / 44 | 38.538 / 35.739% | 46.175 / 40.706% |
| Union | 48 / 44 | 38.729 / 33.851% | 47.540 / 34.056% |
| Connected | 48 / 44 | 38.868 / 35.839% | 47.636 / 41.901% |

The footprint and profile checks account for all ten additional hits per run. The new network improved the outlines by another 1.461 / 1.195 pooled points over profile alone. Keeping every earlier warning hurt the second run substantially.

The unguarded model reduced logical hits from 130 / 117 to 118 / 111 and raised healthy alarms from 1 / 2 to 3 / 3. The connected version kept the previous logical hits and healthy alarm counts. Pooled combined Dice reached 92.375 / 91.860%, yet this experimental model still missed 34 / 38 damaged bags. Large logical masks dominate the combined score.

Test errors guided this study. Replacing an earlier warning can hide a simultaneous defect. The selection rules are hand-designed, and the result needs validation on unseen data.

## Reproduce from the committed archives

```bash
for seed in 42 7; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_dense_silhouette_report "$seed" \
    "shared_dense_extent_$seed.txt.xz" .artifacts/cross/screw_bag
done
```
