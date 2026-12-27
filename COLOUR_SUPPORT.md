# Finding physical defects from unusual colours

The [previous detector](REMNANT.md) missed every marked pixel in 278 and 272 of 432 damaged photos. A small stain may have little effect on component counts or positions. We tested whether learning which colours belong in a normal photograph could recover these misses.

We run the same procedure separately on each collection. We smooth each image and group similar colours into a 64 by 64 by 64 grid. A small neural network learns to distinguish observed colours from randomly generated colours and perturbed examples. We evaluate it once on the grid so inference needs only a lookup per pixel. A separate control measures distance to the nearest occupied grid cell. This can preserve a small, distinct patch even when the network spreads its prediction beyond the edges.

A third check looks for dark background in places where it rarely appeared during training. We estimate the darkness threshold from the outer edges of normal images. This check helped mainly on torn bags. Bright backgrounds can leave no useful region for it to inspect.

Normal validation photos establish the largest usual connected area for each check. We normally keep an existing warning. We allow a large warning to shrink when both colour checks find large regions of comparable size. This compares areas, so two regions at different locations can pass the check. Thresholds, expansion widths and selection rules were chosen manually with benchmark feedback. The procedure needs neither product names nor predefined coordinates.

## Results across all five collections

| Check | Structural Dice 42 / 7 | Mean per damaged photo 42 / 7 | Complete misses 42 / 7 |
|---|---:|---:|---:|
| Previous | 68.26% / 60.49% | 22.76% / 22.33% | 278 / 272 |
| Distance alone | 68.62% / 60.79% | 29.26% / 28.61% | 231 / 226 |
| Neural alone | 68.72% / 60.84% | 29.32% / 27.94% | 236 / 236 |
| Both colour checks | 70.23% / 62.57% | 31.16% / 29.98% | 226 / 222 |
| Background alone | 68.45% / 60.70% | 23.75% / 23.31% | 273 / 267 |
| All checks | 70.51% / 62.86% | 32.15% / 30.96% | 221 / 217 |

The neural network alone missed more defects than the distance check alone. Their combination recovered more than either independently. Two connector predictions at seed 42 and three at seed 7 replaced earlier nonempty warnings. The remaining changes filled empty predictions. Good-photo alarms stayed at 3 and 4 of 575 and logical scores stayed unchanged. Pushpin misses fell by 23 in both runs. Screw-bag misses fell by 19 and 18.

This experiment still misses about half of all physical defects. A damaged part can retain a normal colour. Learning which textures and shapes belong at each component is a remaining challenge. These results are retrospective.

## Verification

Run `python -m normal_parts.colour_support_results` from the repository root for the archived comparison. To repeat the new stage with the original prior counts, run the following in the project environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
folder=$(mktemp -d)
for root in .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} ~/Downloads/juice_bottle; do
    python -m normal_parts.colour_support_check "$root" "$folder"
done
python -m normal_parts.colour_support_results "$folder"
```

The last command replaces the local candidate archive. A repeat fit matched validation limits and archived candidate pixel counts on all 1,568 photographs for both starts. This verifies counts for this stage. Earlier predictions were replayed. Identical counts alone cannot prove identical masks.
