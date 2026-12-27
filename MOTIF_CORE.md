# Finding obstructions and smaller copies of recurring parts

A normal part can surround an opening. A foreign object inside that opening can leave the outline almost unchanged. A detector that excludes the whole part from its search then misses the obstruction. A different failure occurs when an extra part resembles a familiar one at a smaller scale.

## Learning from normal photos

The detector thresholds the template learned by the mobile inventory model. It removes the dark area connected to the outside of the patch and keeps the largest enclosed dark region. This gives an opening without supplied coordinates. We sample the normal appearances of that opening in 360 training photos and calibrate the checks on those and 60 normal validation photos.

For partial obstructions we train a small convolutional network on 350 batches of 20 examples. Half are normal patches. In the others we insert bright texture from a transformed normal patch into part or all of the opening. The network predicts which pixels were covered. Direct predictions missed a bent edge in one run. We use the predicted area to distinguish a small intrusion from a broad obstruction. A small intrusion is localized around the connected bright pixels that reach the interior. A broad obstruction receives the inner area of the opening.

A completely filled opening can disrupt the normal template match. We try a filled version of the template and require unusually bright contents and a weak match for the expected inventory. This check can replace an existing warning up to twice the opening area. The other checks only fill empty predictions.

For smaller copies we search at two thirds of the normal width. The score must beat both the strongest small match on normal photos and the median weakest expected part match. The [existing neural outline model](MOTIF_ZOOM.md) then traces the part with a one-pixel margin.

## Results on screw bags

| Structural Dice | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous warnings | 84.96% | 83.95% |
| Smaller copies alone | 85.22% | 84.21% |
| Opening checks alone | 85.26% | 84.47% |
| Direct neural masks | 85.39% | 84.57% |
| Fixed template masks | 85.30% | 84.51% |
| Restrict changes to empty predictions | 85.36% | 84.35% |
| Full method | **85.51%** | **84.72%** |

The same three previously missed structural photos gained overlap in both runs. Photo 016 reached 52.8% Dice, 070 reached 96.4% and 96.5%, and 071 reached 84.3%. Replacing a warning on 074 raised it to 94.5% in both runs. The detector also proposed a mask on 037, but preserved the existing prediction. No logical prediction or good-photo alarm changed.

Mean structural Dice per damaged bag rose from 70.35% and 69.17% to 73.67% and 72.97%. Complete misses fell from 10 and 11 to 7 and 8 of 82. The second run remains below the pooled structural target. Other products retain their archived predictions.

A fresh fit of both networks and the motif template produced byte-identical candidate count archives to the cached evaluation for both seeds across all 341 bag photos.

The geometry comes from normal photos. The scale, brightness tests, margins and decision rules were selected during retrospective development. The synthetic training task assumes bright obstructions. Generalization to different materials and independent photographs is unverified.

## Reproduce

From the repository root in the vision environment, replay the archive or regenerate the two sets of counts.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.motif_core_results
for seed in 42 7; do
    python -m normal_parts.motif_core_check .artifacts/cross/screw_bag /tmp/core "$seed"
done
python -m normal_parts.motif_core_results /tmp/core
python -m unittest tests.test_motif_core
```
