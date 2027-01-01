# Compare patches in the same orientation

The [scale experiment](SHARED_DENSITY.md) recovered one large object. Other missed examples included an unfamiliar nut, a different fastener and damage near the end of a part. Two normal parts seen at different angles can look very different in a square crop. We tested whether aligning small patches makes it easier to recognize an unfamiliar one.

## Learning from healthy photographs

The optional PoseReview uses the earlier enclosure check. Only screw bags qualified. In each image it samples neighborhoods near bright pixels, excluding consistently dark areas and areas with frequent bright markings learned from training images. The strongest local direction of brightness change determines how to turn the sampling grid. The fixed-axis control keeps only the sign correction.

Each patch contains 9 × 9 samples of brightness, fine texture and the difference between blue and red. A denoising autoencoder learns to reconstruct these 243 numbers from noisy inputs through a 28-number representation. We compare three ways of scoring a patch.

* Linear search compares 28 principal components with those of healthy patches.
* Reconstruction error measures how much the autoencoder changed the input.
* Neural search compares the 28 numbers from the encoder with those of healthy patches.

Both searches use approximate nearest neighbors. Healthy validation photos set a separate maximum score for each method and smoothing scale. The controls below fill empty predictions above that maximum using the middle smoothing scale. They keep pixels above 65% of the peak.

The selected review uses the neural search mask. It requires a large affected area or a supporting linear score. Replacing an existing warning also requires evidence from a broader neighborhood and a substantially larger mask. Score agreement does not guarantee spatial overlap. We chose the cutoffs retrospectively. An earlier rule expanded the warning on photo 073 too far, so we strengthened the evidence required to replace smaller warnings.

## Results on 341 screw bag photographs

Each pair shows seeds 42 and 7. A hit means at least one predicted pixel overlaps the annotation.

| Comparison | Pooled structural Dice | Mean Dice per damaged photo | Hits out of 82 | Healthy alarms out of 122 |
|---|---:|---:|---:|---:|
| Previous inspection | 49.95 / 53.42% | 40.44 / 40.46% | 47 / 46 | 4 / 6 |
| Aligned reconstruction error | 49.03 / 49.65% | 40.44 / 40.46% | 47 / 46 | 5 / 11 |
| Aligned linear search | 51.96 / 55.34% | 42.79 / 42.81% | 51 / 50 | 4 / 6 |
| Aligned neural search | 51.61 / 56.44% | 43.46 / 43.53% | 52 / 51 | 7 / 7 |
| Selected rule with fixed axes | 51.56 / 53.64% | 40.97 / 40.70% | 48 / 47 | 4 / 6 |
| Selected rule with alignment | **57.64 / 56.70%** | **44.23 / 43.53%** | **52 / 51** | **4 / 6** |

Both runs recovered photos 026, 040, 059, 062 and 063. The first run also improved existing outlines on 061 and 078. Some hits remain incomplete. For example, on 062 the detector covered only 825 / 886 of 5,876 annotated pixels. The two runs share the same test images. The comparison supports alignment on this benchmark and leaves transfer to new products unproven.

## Five-product totals

The four other collections retain their previous counts. No logical or healthy counts changed. Across five products, pooled logical Dice is 85.42 / 85.47%, structural Dice 77.30 / 76.67% and combined Dice 84.73 / 84.70%. Mean structural Dice per damaged photo is 47.76 / 47.16%. The inspector overlaps 292 / 286 of 432 damaged photos. Eleven of fifteen pooled targets pass. The 85% structural target remains open for all products except juice bottles.

## Reproduction

Use the repository vision environment. The check saves candidate scores and pixel counts for the fixed-axis and aligned versions. The live comparison retrains the prior and the aligned model and checks each prior prediction and every candidate against the archive. The report applies the same selection function used for inference.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=.artifacts/cross/screw_bag
for seed in 42 7; do
    for aligned in 0 1; do
        python -B -m normal_parts.shared_pose_check "$root" "$seed" "$aligned" | gzip -9n | base64 > "shared_pose_${seed}_$aligned.txt"
    done
    python -B -m normal_parts.shared_pose_live "$root" "$seed"
done
python -B -m normal_parts.shared_pose_report
python -B -m unittest tests.test_shared_pose
```

For inference call PoseReview.learn(train, valid, seed) with healthy image arrays, then predict(image). The default Inspector remains unchanged.
